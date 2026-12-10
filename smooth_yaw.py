"""修根朝向的硬跳: 对根 yaw 做零相位高斯平滑, 把 100 度/0.1 秒的瞬跳变成约 0.5 秒的转身.

只做刚体绕竖轴旋转, 不改任何关节角, 舞蹈本身不变.
产出 val_new_fix2 (39s) 与其 0.85 倍速版 val_new_fix2_slow85.
"""
import numpy as np, os
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot

SRC = "./data/npz/val_new_fix/new_dance.npz"
SIGMA_SEC = 0.25
K_SLOW = 0.85

d = np.load(SRC)
jp = np.asarray(d["joint_pos"], np.float64).copy()
bp = np.asarray(d["body_pos_w"], np.float64).copy()
bq = np.asarray(d["body_quat_w"], np.float64).copy()
fps = float(np.asarray(d["fps"]).ravel()[0])
T, NB = bp.shape[0], bp.shape[1]


def yaw_of(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


for i in range(1, T):
    flip = (bq[i] * bq[i - 1]).sum(-1) < 0
    bq[i, flip] *= -1

yaw0 = np.unwrap(yaw_of(bq[:, 0, :]))
yaw1 = gaussian_filter1d(yaw0, sigma=SIGMA_SEC * fps, mode="nearest")
corr = yaw1 - yaw0
print(f"根朝向平滑: sigma={SIGMA_SEC}s, 平均校正 {np.degrees(np.abs(corr)).mean():.1f} 度, "
      f"最大 {np.degrees(np.abs(corr).max()):.1f} 度, 末值偏移 {np.degrees(corr[-1]):+.1f} 度")

root_p = bp[:, 0:1, :]
rel = bp - root_p
c, s = np.cos(corr), np.sin(corr)
x, y = rel[..., 0].copy(), rel[..., 1].copy()
rel[..., 0] = c[:, None] * x - s[:, None] * y
rel[..., 1] = s[:, None] * x + c[:, None] * y
bp = root_p + rel

qz = np.stack([np.cos(corr / 2), np.zeros(T), np.zeros(T), np.sin(corr / 2)], -1)


def qmul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw], -1)


bq = qmul(qz[:, None, :], bq)
bq /= np.linalg.norm(bq, axis=-1, keepdims=True)

yaw2 = np.unwrap(yaw_of(bq[:, 0, :]))
print(f"修后根转身峰值 {np.abs(np.diff(yaw2) * fps).max() * 57.2958:.0f} deg/s "
      f"(修前 {np.abs(np.diff(yaw0) * fps).max() * 57.2958:.0f} deg/s)")


def vel_from(jp_, bp_, bq_, fps_):
    n = jp_.shape[0]
    jvel = np.clip(np.gradient(jp_, axis=0) * fps_, -16.0, 16.0)
    blin = np.clip(np.gradient(bp_, axis=0) * fps_, -3.0, 3.0)
    bang = np.zeros((n, bq_.shape[1], 3))
    for b in range(bq_.shape[1]):
        q = bq_[:, b, :]
        xyzw = np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], -1)
        r = Rot.from_quat(xyzw)
        rv = (r[1:] * r[:-1].inv()).as_rotvec() * fps_
        bang[:-1, b] = rv
        bang[-1, b] = bang[-2, b]
    return jvel, blin, np.clip(bang, -16.0, 16.0)


def save(dst, jp_, bp_, bq_, fps_):
    jvel, blin, bang = vel_from(jp_, bp_, bq_, fps_)
    os.makedirs(dst, exist_ok=True)
    np.savez(f"{dst}/new_dance.npz",
             joint_pos=jp_.astype(np.float32), joint_vel=jvel.astype(np.float32),
             body_pos_w=bp_.astype(np.float32), body_quat_w=bq_.astype(np.float32),
             body_lin_vel_w=blin.astype(np.float32), body_ang_vel_w=bang.astype(np.float32),
             fps=np.asarray(d["fps"]), input_fps=np.asarray(d["input_fps"]),
             joint_names=np.asarray([str(x) for x in d["joint_names"]]),
             body_names=np.asarray([str(x) for x in d["body_names"]]),
             source=np.asarray(d["source"]))
    print(f"  saved {dst}  frames={jp_.shape[0]} ({jp_.shape[0]/fps_:.1f}s) "
          f"关节峰{np.abs(jvel).max():.1f} body线峰{np.abs(blin).max():.2f} body角峰{np.abs(bang).max():.1f}")


save("./data/npz/val_new_fix2", jp, bp, bq, fps)

# ---- 时间重采样到 0.85 倍速 ----
T2 = int(round(T / K_SLOW))
t_src = np.arange(T2) * K_SLOW
i0 = np.floor(t_src).astype(int).clip(0, T - 1)
i1 = np.minimum(i0 + 1, T - 1)
w = (t_src - i0)[:, None]


def lerp(x):
    sh = (-1,) + (1,) * (x.ndim - 1)
    return (1 - w.reshape(sh)) * x[i0] + w.reshape(sh) * x[i1]


jp2, bp2 = lerp(jp), lerp(bp)
bq2 = np.zeros((T2, NB, 4))
for b in range(NB):
    q = bq[:, b, :]
    xyzw = np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], -1)
    ww = w[:, 0][:, None]
    dot = (xyzw[i0] * xyzw[i1]).sum(-1, keepdims=True)
    q1 = xyzw[i1] * np.sign(dot)
    qq = (1 - ww) * xyzw[i0] + ww * q1
    qq /= np.linalg.norm(qq, axis=-1, keepdims=True)
    bq2[:, b, 0] = qq[:, 3]
    bq2[:, b, 1] = qq[:, 0]
    bq2[:, b, 2] = qq[:, 1]
    bq2[:, b, 3] = qq[:, 2]

save(f"./data/npz/val_new_fix2_slow{int(K_SLOW*100)}", jp2, bp2, bq2, fps)
