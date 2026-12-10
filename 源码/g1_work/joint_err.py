import sys, numpy as np
sys.path.insert(0, "../ljy_Demo/supermimic/NJU-SuperMimic/scripts")
import render_video as rv
from pathlib import Path
files = ["./data/npz/val_new_cut39_tail/new_dance.npz"]
res = rv.rollout(Path("./logs/g1_choreo_ft/ckpt_0300000.pt"), files, 1950, "cuda:0")
c = res[0]
rq, gq = c["robot_q"], c["ref_q"]   # (T, 7+29)
robot_j, ref_j = rq[:, 7:], gq[:, 7:]
names = ["left_hip_pitch","left_hip_roll","left_hip_yaw","left_knee","left_ankle_pitch","left_ankle_roll",
         "right_hip_pitch","right_hip_roll","right_hip_yaw","right_knee","right_ankle_pitch","right_ankle_roll",
         "waist_yaw","waist_roll","waist_pitch",
         "left_shoulder_pitch","left_shoulder_roll","left_shoulder_yaw","left_elbow","left_wrist_roll","left_wrist_pitch","left_wrist_yaw",
         "right_shoulder_pitch","right_shoulder_roll","right_shoulder_yaw","right_elbow","right_wrist_roll","right_wrist_pitch","right_wrist_yaw"]
err = np.abs(robot_j - ref_j)
rows = []
for i, n in enumerate(names):
    rows.append((n, float(err[:, i].mean()), float(err[:, i].max()), float(np.abs(ref_j[:, i]).mean())))
rows.sort(key=lambda x: -x[1])
print("joint                    mean_err  max_err  ref_amp")
for n, m, mx, amp in rows:
    print(f"{n:26s} {m:8.3f} {mx:8.3f} {amp:8.3f}")
print("OVERALL mean_err", round(float(err.mean()),3))
