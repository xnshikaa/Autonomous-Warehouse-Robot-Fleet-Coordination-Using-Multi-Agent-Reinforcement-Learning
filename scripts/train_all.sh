#!/usr/bin/env bash
# Train QMIX and IQL for N=5/10/20 with the given seeds. Re-running resumes unfinished runs
# (each run dir holds latest.pt with networks, optimiser, RNG state and replay buffer).
set -euo pipefail
SEEDS=${SEEDS:-"1 2"}
export MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1
mkdir -p runs/main runs/logs
for n in 20 10 5; do for alg in qmix iql; do for s in $SEEDS; do
  out=runs/main/${alg}_n${n}_s${s}
  [ -f "$out/DONE" ] && continue
  nohup python -m src.fleet.train --config configs/fleet/${alg}_n${n}.json --out "$out" --seed "$s" \
     --mlflow-dir runs/mlflow > runs/logs/${alg}_n${n}_s${s}.log 2>&1 &
  sleep 3
done; done; done
wait
