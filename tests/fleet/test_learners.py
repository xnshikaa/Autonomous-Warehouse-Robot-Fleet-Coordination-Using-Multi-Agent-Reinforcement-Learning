"""QMIX / IQL learner tests: shapes, monotonicity, TD targets, learning, checkpoints."""

import json

import numpy as np
import pytest
import torch

from src.fleet.env import FleetEnv
from src.fleet.features import OBS_DIM, FeatureEncoder, state_dim
from src.fleet.layout import NUM_ACTIONS
from src.fleet.learners import IQLLearner, QMIXLearner, ReplayBuffer
from src.fleet.policies import CheckpointError, LearnedPolicy, load_policy
from src.fleet.scenarios import generate_scenario
from src.fleet.train import Trainer


def test_observation_and_state_dimensions_for_all_fleets():
    for n in (5, 10, 20):
        env = FleetEnv(n)
        env.reset(generate_scenario("validation", 0, n))
        enc = FeatureEncoder(env)
        obs, s = enc.observations(), enc.state()
        assert obs.shape == (n, OBS_DIM) == (n, 161)
        assert s.shape == (state_dim(n),) == (7 * n + 3,)
        assert np.isfinite(obs).all() and np.abs(obs).max() <= 1.0 + 1e-6


def test_observation_is_local_robot_sees_neighbour():
    env = FleetEnv(2)
    env.reset(generate_scenario("validation", 0, 2))
    env.robots[0].pos, env.robots[1].pos = (8, 11), (9, 11)
    obs = FeatureEncoder(env).observations()
    window = obs[0, 49:98].reshape(7, 7)
    assert window[3, 4] == 1.0 and window[3, 3] == 0.0   # neighbour to the right, self not marked
    env.robots[1].pos = (15, 18)
    obs = FeatureEncoder(env).observations()
    assert obs[0, 49:98].sum() == 0.0                       # out of sensor range


def test_mixer_is_monotonic_in_every_agent_q():
    torch.manual_seed(0)
    learner = QMIXLearner(5, OBS_DIM, state_dim(5), NUM_ACTIONS)
    qs = torch.randn(64, 5, requires_grad=True)
    states = torch.randn(64, state_dim(5))
    q_tot = learner.mixer(qs, states).sum()
    q_tot.backward()
    assert (qs.grad >= 0).all()


def test_decentralised_argmax_maximises_q_tot():
    """With a monotonic mixer, per-agent greedy actions give the max joint Q_tot."""
    torch.manual_seed(1)
    n = 3
    learner = QMIXLearner(n, 4, 6, 3)
    obs = torch.randn(1, n, 4)
    state = torch.randn(1, 6)
    with torch.no_grad():
        q = learner.agent(obs)[0]
        greedy = q.argmax(-1)
        best = max(
            learner.mixer(q[torch.arange(n), torch.tensor(joint)].unsqueeze(0), state).item()
            for joint in np.ndindex(*(3,) * n)
        )
        got = learner.mixer(q[torch.arange(n), greedy].unsqueeze(0), state).item()
    assert got == pytest.approx(best, abs=1e-6)


def _batch(n, obs_dim, sdim, b=32, done=0.0):
    return {"obs": torch.randn(b, n, obs_dim), "next_obs": torch.randn(b, n, obs_dim),
            "state": torch.randn(b, sdim), "next_state": torch.randn(b, sdim),
            "actions": torch.randint(0, 5, (b, n)), "reward": torch.randn(b), "done": torch.full((b,), done),
            "next_mask": torch.ones(b, n, 5, dtype=torch.bool)}


def test_terminal_transitions_do_not_bootstrap():
    learner = QMIXLearner(2, 8, 4, 5)
    b = _batch(2, 8, 4, done=1.0)
    learner.mixer.zero_grad()
    out = learner.update(b)
    assert out["target"] == pytest.approx(b["reward"].mean().item(), abs=1e-5)


def test_target_networks_sync_on_schedule():
    learner = QMIXLearner(2, 8, 4, 5, target_update=3)
    for i in range(3):
        learner.update(_batch(2, 8, 4))
        same = all(torch.equal(a, b) for a, b in zip(learner.agent.state_dict().values(),
                                                     learner.target_agent.state_dict().values()))
        assert same == (i == 2)


def test_masked_actions_never_selected():
    learner = QMIXLearner(2, 8, 4, 5)
    rng = np.random.default_rng(0)
    mask = np.array([[False, False, False, False, True], [True, False, False, False, False]])
    for eps in (0.0, 1.0):
        for _ in range(50):
            a = learner.act(np.random.randn(2, 8).astype(np.float32), mask, eps, rng)
            assert a[0] == 4 and a[1] == 0


@pytest.mark.parametrize("cls", [QMIXLearner, IQLLearner])
def test_learners_fit_a_cooperative_one_step_game(cls):
    """Two agents, reward 1 only if both pick action 1. Both learners must find it."""
    torch.manual_seed(0)
    learner = cls(2, 2, 2, 2, hidden=32, mixing_hidden=8, lr=5e-3, target_update=50)
    buf = ReplayBuffer(2000, 2, 2, 2, 2, seed=0)
    rng = np.random.default_rng(0)
    obs = np.ones((2, 2), np.float32)
    for _ in range(2000):
        a = rng.integers(0, 2, 2)
        r = float(a[0] == 1 and a[1] == 1)
        buf.add(obs, np.ones(2), a, r, obs, np.ones(2), np.ones((2, 2), bool), True)
    for _ in range(600):
        learner.update(buf.sample(64))
    greedy = learner.act(obs, np.ones((2, 2), bool), 0.0, rng)
    assert greedy.tolist() == [1, 1]


def test_training_runs_saves_and_loads_checkpoint(tmp_path):
    cfg = {"algorithm": "QMIX", "fleet_size": 5, "episodes": 3, "warmup_transitions": 100, "eval_every": 3,
           "checkpoint_every": 3, "validation_scenarios": 2, "buffer_capacity": 2000}
    trainer = Trainer(cfg, tmp_path, seed=0)
    before = {k: v.clone() for k, v in trainer.learner.agent.state_dict().items()}
    trainer.train()
    after = trainer.learner.agent.state_dict()
    assert trainer.learner.updates > 0
    assert any(not torch.equal(before[k], after[k]) for k in before)   # genuine gradient updates
    assert (tmp_path / "episodes.csv").exists() and (tmp_path / "validation.csv").exists()
    meta = json.loads((tmp_path / "config.json").read_text())
    assert meta["obs_dim"] == OBS_DIM
    env = FleetEnv(5)
    env.reset(generate_scenario("validation", 0, 5))
    policy = load_policy("QMIX", env, tmp_path / "best_policy.pt")
    assert isinstance(policy, LearnedPolicy)
    assert len(policy.act()) == 5
    with pytest.raises(CheckpointError):
        load_policy("QMIX", FleetEnv(10), tmp_path / "best_policy.pt")   # wrong fleet size
    with pytest.raises(CheckpointError):
        load_policy("IQL", env, tmp_path / "best_policy.pt")             # wrong algorithm
    with pytest.raises(CheckpointError):
        load_policy("QMIX", env, None)                                    # no silent fallback


def test_numpy_inference_matches_torch_and_npz_export(tmp_path):
    from src.fleet.policies import NumpyAgent, _agent_state_to_numpy, export_npz
    from src.fleet.learners import AgentNet
    net = AgentNet(OBS_DIM, NUM_ACTIONS, 128)
    obs = np.random.default_rng(0).standard_normal((20, OBS_DIM)).astype(np.float32)
    with torch.no_grad():
        ref = net(torch.from_numpy(obs)).numpy()
    np.testing.assert_allclose(NumpyAgent(_agent_state_to_numpy(net.state_dict()))(obs), ref, atol=1e-5)
    meta = {"env_version": "fleet-v2.0", "architecture": {"algorithm": "QMIX", "num_agents": 5, "obs_dim": OBS_DIM,
                                                         "n_actions": NUM_ACTIONS, "agent_hidden": 128}}
    torch.save({"agent": net.state_dict(), "metadata": meta}, tmp_path / "p.pt")
    export_npz(tmp_path / "p.pt", tmp_path / "p.npz")
    env = FleetEnv(5)
    env.reset(generate_scenario("validation", 0, 5))
    a = LearnedPolicy(tmp_path / "p.pt", env).act()
    b = LearnedPolicy(tmp_path / "p.npz", env).act()
    assert a == b
