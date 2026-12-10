"""把 new_dance 参考数据清洗到训练池的干净程度: 中值去尖峰 + 低通 + 速度截断."""
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation as Rot

SRC = "./data/npz/val_new_cut39/new_dance.npz"
WRIST = [19, 20, 21, 26, 27, 28]

d = np.load(SRC)
jp0 = np.asarray(d["joint_pos"], np.float64)
bp0 = np.asarray(d["body_pos_w"], np.float64)
bq0 = np.asarray(d["body_quat_w"], np.float64)
fps = float(np.asarray(d["fps"]).ravel()[0])
T, NB = bp0.shape[0], bp0.shape[1]

bq0 = bq0.copy()
for i in range(1, T):
    flip = (bq0[i] * bq0[i - 1]).sum(-1) < 0
    bq0[i, flip] *= -1

def lpf(x, hz):
    b, a = butter(2, hz / (fps / 2), btype="low")
    return filtfilt(b, a, x, axis=0)

def peaks(jp, bp):
    jv = np.abs(np.gradient(jp, axis=0) * fps).max()
    lin = np.linalg.norm(np.gradient(bp, axis=0) * fps, axis=-1).max()
    return jv, lin

def ang_peak(bq):
    flat = bq.reshape(-1, 4)
    q = np.stack([flat[:, 1], flat[:, 2], flat[:, 3], flat[:, 0]], -1)
    r = Rot.from_quat(q)
    rel = r[1:] * r[:-1].inv()
    return np.abs(rel.as_rotvec() * fps).max()

print("原始     : 关节 %5.1f rad/s | body线 %6.2f m/s | body角 %6.1f rad/s" % (*peaks(jp0, bp0), ang_peak(bq0)))
print("训练池   : 关节  16.0 rad/s | body线   2.38 m/s | body角   10.2 rad/s  (目标水平)")

best = None
for med, hz in [(3, 8.0), (5, 8.0), (5, 6.0), (7, 6.0), (5, 4.0), (7, 4.0)]:
    jp = median_filter(jp0, size=(med, 1), mode="nearest") if med > 1 else jp0
    bp = median_filter(bp0, size=(med, 1, 1), mode="nearest") if med > 1 else bp0
    bq = median_filter(bq0, size=(med, 1, 1), mode="nearest") if med > 1 else bq0
    jp, bp, bq = lpf(jp, hz), lpf(bp, hz), lpf(bq, hz)
    bq /= np.linalg.norm(bq, axis=-1, keepdims=True)
    jv, lin = peaks(jp, bp)
    dev = np.abs(jp - jp0).mean()
    print(f"med{med}+{hz:.0f}Hz: 关节 {jv:5.1f} rad/s | body线 {lin:6.2f} m/s | body角 {ang_peak(bq):6.1f} | 关节偏离 {dev:.3f} rad")
    if (med, hz) == (5, 6.0):
        best = (jp, bp, bq)

jp, bp, bq = best
jp = jp.copy()
jp[:, WRIST] = 0.0

jvel = np.clip(np.gradient(jp, axis=0) * fps, -16.0, 16.0)
blin = np.gradient(bp, axis=0) * fps
blin = np.clip(blin, -3.0, 3.0)
flat = bq.reshape(-1, 4)
q = np.stack([flat[:, 1], flat[:, 2], flat[:, 3], flat[:, 0]], -1)
r = Rot.from_quat(q)
rel = r[1:] * r[:-1].inv()
wv = rel.as_rotvec() * fps
bang = np.zeros((T * NB, 3))
bang[:-1] = wv
bang[-1] = bang[-2]
bang = np.clip(bang.reshape(T, NB, 3), -16.0, 16.0)

import os
DST = "./data/npz/val_new_clean"
os.makedirs(DST, exist_ok=True)
np.savez(f"{DST}/new_dance.npz",
         joint_pos=jp.astype(np.float32), joint_vel=jvel.astype(np.float32),
         body_pos_w=bp.astype(np.float32), body_quat_w=bq.astype(np.float32),
         body_lin_vel_w=blin.astype(np.float32), body_ang_vel_w=bang.astype(np.float32),
         fps=np.asarray(d["fps"]), input_fps=np.asarray(d["input_fps"]),
         joint_names=np.asarray([str(x) for x in d["joint_names"]]),
         body_names=np.asarray([str(x) for x in d["body_names"]]),
         source=np.asarray(d["source"]))
print("\n最终: 关节 %5.1f rad/s | body线 %6.2f m/s | body角 %6.1f rad/s" % (*peaks(jp, bp), ang_peak(bq)))
print("saved", DST)
