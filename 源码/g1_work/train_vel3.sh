#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
set -euo pipefail
cd "$ROOT/../ljy_Demo/supermimic/NJU-SuperMimic"

RUN_NAME=${RUN_NAME:-g1_choreo_vel3}
TOTAL_ITERS=${TOTAL_ITERS:-301000}
MAX_HOURS=${MAX_HOURS:-2.0}
PRE=$ROOT/logs/g1_choreo_ft/ckpt_0300000.pt
POOL=$ROOT/data_npz/choreo_pool_vel
LR=${LR:-5e-5}

# vel3: 针对 vel2 的退步（朝向崩/僵硬/偏移）做 reward 重平衡。
#  - 关闭 tilt_hinge（vel2 的 2.0 压制了躯干转动，导致 yaw 崩到 100°+）
#  - foot_slip 从 1.0 降到 0.2（保留防滑步，但不再锁死脚动作）
#  - root_ori 权重 0.5->1.5（强化朝向追踪，解决"与参考不符"）
#  - root_pos 权重 0.5->1.0（强化根位置追踪，解决"位置偏移"）
#  - ang_vel std 1.5->3.14、action_rate -0.1->-0.02（放松动作惩罚，解决"僵硬"）
#  已在 rewards.py / tracking_env_cfg.py 里改好（两侧同步），此处只传 foot_slip。
args=(
  --run-name "$RUN_NAME"
  --log-root "$ROOT/logs"
  --resume "$PRE"
  --resume-reset-sampler
  --data.npz-dir "$POOL"
  --env.num-envs 2048 --env.replay-capacity 1000
  --env.foot-slip-weight 0.2
  --wm-trainer.batch-size 1024 --wm-trainer.batches-per-update 10
  --wm-trainer.compile None
  --policy-trainer.batch-size 2048 --policy-trainer.compile None
  --schedule.total-iterations "$TOTAL_ITERS"
  --schedule.max-hours "$MAX_HOURS"
  --schedule.lr-constant "$LR"
  --schedule.checkpoint-interval 1000 --schedule.log-interval 50
)
exec .venv/bin/sm-train "${args[@]}"
