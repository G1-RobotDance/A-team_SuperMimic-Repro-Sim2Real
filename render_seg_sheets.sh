#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="$(pwd)/../../ljy_Demo/supermimic/NJU-SuperMimic/.venv/bin/python
mkdir -p /tmp/seg_vids /tmp/seg_sheets
SEGS="fuguang_crop hiphop jam_5to15 kaitian kongyunji_crop lantingxu_crop lunba_crop mirotic_part1 mirotic_part2 mirotic_part3 mirotic_part4 qunqing_crop30 raise tangjiao val3 val4_qinggu val5 val6_0to25"
for n in $SEGS; do
  echo "== RENDER $n"
  $PY render_blue_motion.py --npz npz/$n.npz --out /tmp/seg_vids/$n.mp4 --fps 4 --width 320 --height 240 --upright --max-tilt 8 --cam-static --azimuth 90 --distance 4.0 > /tmp/seg_vids/$n.log 2>&1 && echo "  ok" || echo "  FAIL $n"
done
echo ALL_RENDER_DONE
