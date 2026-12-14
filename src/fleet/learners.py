"""QMIX and IQL learners for fleet-v2.

QMIX (Rashid et al., 2018):
  Q_tot(s, u) = Mixer([Q_1(o_1,u_1) ... Q_N(o_N,u_N)], s)
  The mixer weights come from hypernetworks conditioned on the global state and
  pass through abs(), so dQ_tot/dQ_i >= 0 for every agent. Hence the joint
  greedy action is obtained by each agent taking argmax_u Q_i(o_i, u), which is
  what decentralised execution does.
  TD target: y = r + gamma * (1 - done) * Q_tot^-(s', argmax_u' Q_i(o'_i, u'))   [Double-Q,
  greedy actions from the online agent net restricted to legal actions, values
  from the target agent net + target mixer].

IQL: the same shared agent network trained per agent on the same team reward,
without a mixer: y_i = r + gamma * (1 - done) * Q_i^-(o'_i, argmax Q_i(o'_i, .)).
Using the same reward and network isolates the contribution of the mixer.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.marl.qmix_network import QMIXMixer  # the repo's mixer is mathematically correct; reused


class AgentNet(nn.Module):
    """Shared per-robot utility network Q_i(o_i, .)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ReplayBuffer:
    """Flat circular buffer of joint transitions (float16 observations)."""

    def __init__(self, capacity: int, n: int, obs_dim: int, state_dim: int, n_actions: int, seed: int):
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.obs = np.zeros((capacity, n, obs_dim), np.float16)
        self.next_obs = np.zeros((capacity, n, obs_dim), np.float16)
        self.state = np.zeros((capacity, state_dim), np.float32)
        self.next_state = np.zeros((capacity, state_dim), np.float32)
        self.actions = np.zeros((capacity, n), np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.next_mask = np.zeros((capacity, n, n_actions), bool)
        self.rng = np.random.default_rng(seed)

    def add(self, obs, state, actions, reward, next_obs, next_state, next_mask, done) -> None:
        i = self.ptr
        self.obs[i], self.state[i], self.actions[i] = obs, state, actions
        self.reward[i], self.next_obs[i], self.next_state[i] = reward, next_obs, next_state
        self.next_mask[i], self.done[i] = next_mask, float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int) -> dict[str, torch.Tensor]:
        idx = self.rng.integers(0, self.size, size=batch)
        return {
            "obs": torch.from_numpy(self.obs[idx].astype(np.float32)),
            "next_obs": torch.from_numpy(self.next_obs[idx].astype(np.float32)),
            "state": torch.from_numpy(self.state[idx]),
            "next_state": torch.from_numpy(self.next_state[idx]),
            "actions": torch.from_numpy(self.actions[idx]),
            "reward": torch.from_numpy(self.reward[idx]),
            "done": torch.from_numpy(self.done[idx]),
            "next_mask": torch.from_numpy(self.next_mask[idx]),
        }

    def state_dict(self) -> dict:
        keys = ("obs", "next_obs", "state", "next_state", "actions", "reward", "done", "next_mask")
        data = {k: getattr(self, k)[: self.size] if self.size < self.capacity else getattr(self, k) for k in keys}
        return {"size": self.size, "ptr": self.ptr, "rng": self.rng.bit_generator.state, **data}

    def load_state_dict(self, d: dict) -> None:
        self.size, self.ptr = int(d["size"]), int(d["ptr"])
        for k in ("obs", "next_obs", "state", "next_state", "actions", "reward", "done", "next_mask"):
            getattr(self, k)[: len(d[k])] = d[k]
        self.rng.bit_generator.state = d["rng"]


class Learner:
    algorithm = "base"

    def __init__(self, n: int, obs_dim: int, state_dim: int, n_actions: int, *, hidden: int = 128,
                 mixing_hidden: int = 32, lr: float = 5e-4, gamma: float = 0.99,
                 target_update: int = 200, grad_clip: float = 10.0, double_q: bool = True,
                 target_tau: float | None = None):
        self.n, self.obs_dim, self.state_dim, self.n_actions = n, obs_dim, state_dim, n_actions
        self.hidden, self.mixing_hidden = hidden, mixing_hidden
        self.gamma, self.target_update, self.grad_clip, self.double_q = gamma, target_update, grad_clip, double_q
        self.lr = lr
        self.target_tau = target_tau   # soft (Polyak) target updates when set, else hard sync every target_update
        self.agent = AgentNet(obs_dim, n_actions, hidden)
        self.target_agent = copy.deepcopy(self.agent)
        self.updates = 0

    def parameters(self):
        return list(self.agent.parameters())

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.agent(torch.as_tensor(obs, dtype=torch.float32)).numpy()

    def act(self, obs: np.ndarray, mask: np.ndarray, epsilon: float, rng: np.random.Generator) -> np.ndarray:
        q = self.q_values(obs)
        q[~mask] = -np.inf
        greedy = q.argmax(axis=1)
        if epsilon <= 0:
            return greedy
        explore = rng.random(self.n) < epsilon
        random_actions = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
        return np.where(explore, random_actions, greedy)

    def _next_agent_values(self, b) -> torch.Tensor:
        """Per-agent bootstrap values max_u' Q^-(o', u') with legal-action masking (Double-Q)."""
        with torch.no_grad():
            target_q = self.target_agent(b["next_obs"])
            mask = b["next_mask"]
            if self.double_q:
                online = self.agent(b["next_obs"]).masked_fill(~mask, -1e9)
                best = online.argmax(dim=-1, keepdim=True)
                return target_q.gather(-1, best).squeeze(-1)
            return target_q.masked_fill(~mask, -1e9).max(dim=-1).values

    def _optimize(self, loss: torch.Tensor) -> float:
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip)
        self.optimizer.step()
        self.updates += 1
        if self.target_tau is not None:
            self.soft_update(self.target_tau)
        elif self.updates % self.target_update == 0:
            self.sync_targets()
        return float(grad_norm)

    def sync_targets(self) -> None:
        self.target_agent.load_state_dict(self.agent.state_dict())

    def _online_target_pairs(self):
        return [(self.agent, self.target_agent)]

    @torch.no_grad()
    def soft_update(self, tau: float) -> None:
        for online, target in self._online_target_pairs():
            for p, tp in zip(online.parameters(), target.parameters()):
                tp.mul_(1.0 - tau).add_(p, alpha=tau)

    def state_dict(self) -> dict:
        return {"agent": self.agent.state_dict(), "target_agent": self.target_agent.state_dict(),
                "optimizer": self.optimizer.state_dict(), "updates": self.updates}

    def load_state_dict(self, d: dict) -> None:
        self.agent.load_state_dict(d["agent"])
        self.target_agent.load_state_dict(d["target_agent"])
        self.optimizer.load_state_dict(d["optimizer"])
        self.updates = int(d["updates"])

    def architecture(self) -> dict:
        return {"algorithm": self.algorithm, "num_agents": self.n, "obs_dim": self.obs_dim,
                "state_dim": self.state_dim, "n_actions": self.n_actions, "agent_hidden": self.hidden,
                "mixing_hidden": self.mixing_hidden if self.algorithm == "QMIX" else None}


class QMIXLearner(Learner):
    algorithm = "QMIX"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mixer = QMIXMixer(num_agents=self.n, state_dim=self.state_dim, mixing_hidden_dim=self.mixing_hidden)
        self.target_mixer = copy.deepcopy(self.mixer)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

    def parameters(self):
        return list(self.agent.parameters()) + list(self.mixer.parameters())

    def update(self, b: dict[str, torch.Tensor]) -> dict[str, float]:
        q = self.agent(b["obs"])                                    # (B, N, A)
        chosen = q.gather(-1, b["actions"].unsqueeze(-1)).squeeze(-1)  # (B, N)
        q_tot = self.mixer(chosen, b["state"]).squeeze(-1)          # (B,)
        with torch.no_grad():
            next_vals = self._next_agent_values(b)
            next_tot = self.target_mixer(next_vals, b["next_state"]).squeeze(-1)
            target = b["reward"] + self.gamma * (1.0 - b["done"]) * next_tot
        loss = F.smooth_l1_loss(q_tot, target)
        grad_norm = self._optimize(loss)
        return {"loss": loss.item(), "q_tot": q_tot.mean().item(), "target": target.mean().item(),
                "grad_norm": grad_norm}

    def sync_targets(self) -> None:
        super().sync_targets()
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def _online_target_pairs(self):
        return [(self.agent, self.target_agent), (self.mixer, self.target_mixer)]

    def state_dict(self) -> dict:
        d = super().state_dict()
        d.update(mixer=self.mixer.state_dict(), target_mixer=self.target_mixer.state_dict())
        return d

    def load_state_dict(self, d: dict) -> None:
        self.mixer.load_state_dict(d["mixer"])
        self.target_mixer.load_state_dict(d["target_mixer"])
        super().load_state_dict(d)


class IQLLearner(Learner):
    algorithm = "IQL"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

    def update(self, b: dict[str, torch.Tensor]) -> dict[str, float]:
        q = self.agent(b["obs"])
        chosen = q.gather(-1, b["actions"].unsqueeze(-1)).squeeze(-1)  # (B, N)
        with torch.no_grad():
            next_vals = self._next_agent_values(b)
            target = b["reward"].unsqueeze(-1) + self.gamma * (1.0 - b["done"]).unsqueeze(-1) * next_vals
        loss = F.smooth_l1_loss(chosen, target)
        grad_norm = self._optimize(loss)
        return {"loss": loss.item(), "q_tot": chosen.mean().item(), "target": target.mean().item(),
                "grad_norm": grad_norm}


LEARNERS = {"QMIX": QMIXLearner, "IQL": IQLLearner}
