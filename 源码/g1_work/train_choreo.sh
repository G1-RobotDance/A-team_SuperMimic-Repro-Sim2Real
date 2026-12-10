#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 针对 36 秒编舞的微调：从 pre(ckpt_0292000) 续训，数据池 = tf4_pool 57 段 + 编舞原速/慢速 2 段
# 规模沿用已验证的 g1_dance_ft2 配置（2048 env / batch 1024），不引入新 flag
set -euo pipefail
cd "$ROOT/../ljy_Demo/supermimic/NJU-SuperMimic"

RUN_NAME=${RUN_NAME:-g1_choreo_ft}
TOTAL_ITERS=${TOTAL_ITERS:-312000}
MAX_HOURS=${MAX_HOURS:-6.0}
PRE=${PRE:-$ROOT/ckpt/ckpt_0292000.pt}
POOL=$ROOT/data_npz/choreo_pool

args=(
  --run-name "$RUN_NAME"
  --log-root "$ROOT/logs"
  --resume "$PRE"
  --resume-reset-sampler
  --data.npz-dir "$POOL" --wm-trainer.compile None --policy-trainer.compile None
  --env.num-envs 2048 --env.replay-capacity 1000
  --wm-trainer.batch-size 1024 --wm-trainer.batches-per-update 10
  --policy-trainer.batch-size 2048
  --schedule.total-iterations "$TOTAL_ITERS" --schedule.max-hours "$MAX_HOURS"
  --schedule.checkpoint-interval 1000 --schedule.log-interval 50
)
mkdir -p "$ROOT/logs"
exec .venv/bin/sm-train "${args[@]}"
