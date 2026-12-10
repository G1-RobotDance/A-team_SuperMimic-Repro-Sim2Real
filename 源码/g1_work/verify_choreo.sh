#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 训练中定期验证：对每个新 checkpoint 跑 diag_drift（只测 dance_choreo），记录 xy 误差，低于 1.20 即达标
cd "$ROOT/../ljy_Demo/supermimic/NJU-SuperMimic"
CKPTDIR=$ROOT/logs/g1_choreo_ft
RESULT=$ROOT/logs/choreo_verify.log
NPZDIR=$ROOT/data/npz/val_choreo
BASE=1.20
touch "$RESULT"
while true; do
  # 训练进程还在？
  TPID=$(cat "$ROOT/logs/choreo_train.pid 2>/dev/null)
  if ! ps -p "$TPID" >/dev/null 2>&1; then echo "$(date +%H:%M) TRAIN_DONE" >> "$RESULT"; break; fi
  for ckpt in $(find "$CKPTDIR" -name "ckpt_*.pt" -printf "%T@ %p\n" 2>/dev/null | sort -rn | head -1 | cut -d" " -f2-); do
    tag=$(basename "$ckpt" .pt)
    grep -q "$tag" "$RESULT" && continue
    echo "$(date +%H:%M) VERIFY $tag ..." >> "$RESULT"
    .venv/bin/python scripts/diag_drift.py --ckpt "$ckpt" --npz-dir "$NPZDIR" --clips dance_choreo \
      --out "$ROOT/logs/diag_${tag}.json > /tmp/diag_${tag}.out 2>&1 || { echo "  FAILED" >> "$RESULT"; continue; }
    xy=$(python3 -c "import json; d=json.load(open(\"./logs/diag_${tag}.json\")); print(round(d[\"summary\"][\"mean_xy\"],3))" 2>/dev/null)
    echo "$(date +%H:%M) $tag mean_xy=$xy vs base=$BASE" >> "$RESULT"
  done
  sleep 120
done
