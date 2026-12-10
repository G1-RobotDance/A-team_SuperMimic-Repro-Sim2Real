"""把修好的参考动作整体放慢到 k 倍速, 让策略跟得上 (时间重采样, 速度按 1/k 缩放)."""
import numpy as np, os, sys
from scipy.spatial.transform import Rotation as Rot

K = float(sys.argv[1]) if len(sys.argv) > 1 else 0.85
SRC = "./data/npz/val_new_fix/new_dance.npz"
DST = f"./data/npz/val_new_fix_slow{int(K*100)}"

d = np.load(SRC)
jp = np.asarray(d["joint_pos"], np.float64)
bp = np.asarray(d["body_pos_w"], np.float64)
bq = np.asarray(d["body_quat_w"], np.float64)
fps = float(np.asarray(d["fps"]).ravel()[0])
T, NB = bp.shape[0], bp.shape[1]

T2 = int(round(T / K))
t_src = np.arange(T2) * K                      # 新帧对应的源帧位置
i0 = np.floor(t_src).astype(int).clip(0, T - 1)
i1 = np.minimum(i0 + 1, T - 1)
w = (t_src - i0)[:, None]

def lerp(x):
    return (1 - w.reshape((-1,) + (1,) * (x.ndim - 1))) * x[i0] + w.reshape((-1,) + (1,) * (x.ndim - 1)) * x[i1]

jp2 = lerp(jp)
bp2 = lerp(bp)

bq2 = np.zeros((T2, NB, 4))
for b in range(NB):
    q = bq[:, b, :]
    xyzw = np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], -1)
    r = Rot.from_quat(xyzw)
    r0 = Rot.from_quat(xyzw[i0])
    r1 = Rot.from_quat(xyzw[i1])
    # slerp: scipy 没有直接 batch slerp, 用 (1-w) 的近似: 短弧线性插值后归一
    ww = w[:, 0][:, None]
    dot = (xyzw[i0] * xyzw[i1]).sum(-1, keepdims=True)
    q1 = xyzw[i1] * np.sign(dot)
    qq = (1 - ww) * xyzw[i0] + ww * q1
    qq /= np.linalg.norm(qq, axis=-1, keepdims=True)
    bq2[:, b, 0] = qq[:, 3]
    bq2[:, b, 1] = qq[:, 0]
    bq2[:, b, 2] = qq[:, 1]
    bq2[:, b, 3] = qq[:, 2]

jvel = np.clip(np.gradient(jp2, axis=0) * fps, -16.0, 16.0)
blin = np.clip(np.gradient(bp2, axis=0) * fps, -3.0, 3.0)
bang = np.zeros((T2, NB, 3))
for b in range(NB):
    q = bq2[:, b, :]
    xyzw = np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], -1)
    r = Rot.from_quat(xyzw)
    rv = (r[1:] * r[:-1].inv()).as_rotvec() * fps
    bang[:-1, b] = rv
    bang[-1, b] = bang[-2, b]
bang = np.clip(bang, -16.0, 16.0)

print(f"k={K}: {T} -> {T2} 帧 ({T2/fps:.1f}s), 关节峰值 {np.abs(jvel).max():.1f} rad/s, "
      f"body 峰值 {np.abs(blin).max():.2f} m/s")

os.makedirs(DST, exist_ok=True)
np.savez(f"{DST}/new_dance.npz",
         joint_pos=jp2.astype(np.float32), joint_vel=jvel.astype(np.float32),
         body_pos_w=bp2.astype(np.float32), body_quat_w=bq2.astype(np.float32),
         body_lin_vel_w=blin.astype(np.float32), body_ang_vel_w=bang.astype(np.float32),
         fps=np.asarray(d["fps"]), input_fps=np.asarray(d["input_fps"]),
         joint_names=np.asarray([str(x) for x in d["joint_names"]]),
         body_names=np.asarray([str(x) for x in d["body_names"]]),
         source=np.asarray(d["source"]))
print("saved", DST)
