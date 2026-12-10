#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
set -euo pipefail
cd "$ROOT/../ljy_Demo/supermimic/NJU-SuperMimic"

RUN_NAME=${RUN_NAME:-g1_choreo_vel2}
TOTAL_ITERS=${TOTAL_ITERS:-301000}
MAX_HOURS=${MAX_HOURS:-2.0}
PRE=$ROOT/logs/g1_choreo_ft/ckpt_0300000.pt
POOL=$ROOT/data_npz/choreo_pool_vel
LR=${LR:-5e-5}

args=(
  --run-name "$RUN_NAME"
  --log-root "$ROOT/logs"
  --resume "$PRE"
  --resume-reset-sampler
  --data.npz-dir "$POOL"
  --env.num-envs 2048 --env.replay-capacity 1000
  --env.tilt-hinge-weight 2.0
  --env.foot-slip-weight 1.0
  --wm-trainer.batch-size 1024 --wm-trainer.batches-per-update 10
  --wm-trainer.compile None
  --policy-trainer.batch-size 2048 --policy-trainer.compile None
  --schedule.total-iterations "$TOTAL_ITERS"
  --schedule.max-hours "$MAX_HOURS"
  --schedule.lr-constant "$LR"
  --schedule.checkpoint-interval 1000 --schedule.log-interval 50
)
exec .venv/bin/sm-train "${args[@]}"
