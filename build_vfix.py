"""重建验证数据: 真实速度 + 手腕归零 + 尾部低通(同时作用于关节与body), 不依赖FK."""
import numpy as np, os
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as Rot

SRC = "./data/npz/val_new_cut39/new_dance.npz"
DST = "./data/npz/val_new_cut39_vfix"
WRIST = [19, 20, 21, 26, 27, 28]
LP_HZ, LP_A, LP_B, FADE = 4.0, 30.0, 39.0, 0.5
VMAX = 16.0

d = np.load(SRC)
jp = np.asarray(d["joint_pos"], np.float64)
bp = np.asarray(d["body_pos_w"], np.float64)
bq = np.asarray(d["body_quat_w"], np.float64)
names_j = [str(x) for x in d["joint_names"]]
names_b = [str(x) for x in d["body_names"]]
fps = float(np.asarray(d["fps"]).ravel()[0])
T, NB = jp.shape[0], bp.shape[1]
print(f"src frames={T} ({T/fps:.1f}s) bodies={NB}")

# ---- 四元数连续性
bq = bq.copy()
for i in range(1, T):
    flip = (bq[i] * bq[i - 1]).sum(-1) < 0
    bq[i, flip] *= -1

# ---- 手腕归零
jp[:, WRIST] = 0.0

def lp(x, hz):
    b, a = butter(2, hz / (fps / 2), btype="low")
    return filtfilt(b, a, x, axis=0)

def blend(orig, smooth):
    y = orig.copy()
    a0, a1, nf = int(LP_A * fps), int(LP_B * fps), int(FADE * fps)
    for i in range(a0, min(a1, T)):
        w = 1.0
        if i < a0 + nf:
            w = (i - a0) / nf
        if i > a1 - nf:
            w = max(0.0, (a1 - i) / nf)
        y[i] = (1 - w) * orig[i] + w * smooth[i]
    return y

jp_f = blend(jp, lp(jp, LP_HZ))
bp_f = blend(bp, lp(bp, LP_HZ))
bq_f = blend(bq, lp(bq, LP_HZ))
bq_f /= np.linalg.norm(bq_f, axis=-1, keepdims=True)

# ---- 速度: 中心差分
jvel = np.clip(np.gradient(jp_f, axis=0) * fps, -VMAX, VMAX)
blin = np.gradient(bp_f, axis=0) * fps

flat = bq_f.reshape(-1, 4)
q_xyzw = np.stack([flat[:, 1], flat[:, 2], flat[:, 3], flat[:, 0]], -1)
rot = Rot.from_quat(q_xyzw)
rel = rot[1:] * rot[:-1].inv()
wv = rel.as_rotvec() * fps
bang = np.zeros((T * NB, 3))
bang[:-1] = wv
bang[-1] = bang[-2]
bang = bang.reshape(T, NB, 3)

print(f"关节速度: 峰值 {np.abs(jvel).max():.1f} rad/s, 均值 {np.abs(jvel).mean():.2f}")
print(f"body线速度: 峰值 {np.abs(blin).max():.2f} m/s, 均值 {np.abs(blin).mean():.2f}")
print(f"body角速度: 峰值 {np.abs(bang).max():.2f} rad/s, 均值 {np.abs(bang).mean():.2f}")
# 与原始(清零)对比
print(f"原始 joint_vel 均值 {np.abs(np.asarray(d['joint_vel'])).mean():.3f} -> 现在 {np.abs(jvel).mean():.3f}")

os.makedirs(DST, exist_ok=True)
np.savez(
    f"{DST}/new_dance.npz",
    joint_pos=jp_f.astype(np.float32), joint_vel=jvel.astype(np.float32),
    body_pos_w=bp_f.astype(np.float32), body_quat_w=bq_f.astype(np.float32),
    body_lin_vel_w=blin.astype(np.float32), body_ang_vel_w=bang.astype(np.float32),
    fps=np.asarray(d["fps"]), input_fps=np.asarray(d["input_fps"]),
    joint_names=np.asarray(names_j), body_names=np.asarray(names_b),
    source=np.asarray(d["source"]),
)
print("saved", DST)
