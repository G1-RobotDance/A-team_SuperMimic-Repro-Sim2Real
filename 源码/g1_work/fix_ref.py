"""修复根朝向翻转 + 轻量平滑, 把 new_dance 洗到训练池的干净水平.

翻转证据: 28 帧根 yaw 单帧跳 40-85 度(其中 16 帧 >60 度), 2 帧内累计 -169 度再弹回.
修法: 中值滤波根 yaw 得到无翻转版本, 求每帧校正角 c_t, 把 pelvis 以外所有 body
绕竖直轴旋转 c_t, 再对关节/位置做中值+低通去残抖, 最后按训练池约定算速度.
"""
import numpy as np, os
from scipy.signal import butter, filtfilt
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation as Rot

SRC = "./data/npz/val_new_cut39/new_dance.npz"
DST = "./data/npz/val_new_fix"
WRIST = [19, 20, 21, 26, 27, 28]

d = np.load(SRC)
jp = np.asarray(d["joint_pos"], np.float64).copy()
bp = np.asarray(d["body_pos_w"], np.float64).copy()
bq = np.asarray(d["body_quat_w"], np.float64).copy()
fps = float(np.asarray(d["fps"]).ravel()[0])
T, NB = bp.shape[0], bp.shape[1]
names_b = [str(x) for x in d["body_names"]]

# 四元数连续性
for i in range(1, T):
    flip = (bq[i] * bq[i - 1]).sum(-1) < 0
    bq[i, flip] *= -1

# ---------- 1. 根 yaw 反翻转 ----------
def yaw_of(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

yaw = np.unwrap(yaw_of(bq[:, 0, :]))
# 翻转是"跳一下又弹回": 对帧间增量做中值滤波, 成对反向的大增量被吃掉, 单向快速转身保留
dy = np.diff(yaw)
dy_med = median_filter(dy, size=5, mode="nearest")
yaw_fix = np.concatenate([[yaw[0]], yaw[0] + np.cumsum(dy_med)])
corr = yaw_fix - yaw                      # 每帧需要的校正角(弧度)
nfix = (np.abs(corr) > np.radians(5)).sum()
print(f"根朝向: 翻转影响 {nfix} 帧, 最大校正 {np.degrees(np.abs(corr).max()):.0f} 度, "
      f"末值偏移 {np.degrees(corr[-1]):+.1f} 度")

# 把所有 body 绕 pelvis 竖直轴转 corr
root_p = bp[:, 0:1, :]
rel = bp - root_p
c, s = np.cos(corr), np.sin(corr)
x, y = rel[..., 0].copy(), rel[..., 1].copy()
rel[..., 0] = c[:, None] * x - s[:, None] * y
rel[..., 1] = s[:, None] * x + c[:, None] * y
bp = root_p + rel

# 世界系绕 z 轴的旋转四元数 (wxyz) 右乘到每个 body 上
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
dy2 = np.abs(np.degrees(np.diff(yaw2)))
print(f"修复后根 yaw 单帧最大变化 {dy2.max():.1f} 度 (修复前 84.8 度)")

# ---------- 2. 去残抖 ----------
def lpf(z, hz):
    b, a = butter(2, hz / (fps / 2), btype="low")
    return filtfilt(b, a, z, axis=0)

jp = median_filter(jp, size=(5, 1), mode="nearest")
bp = median_filter(bp, size=(5, 1, 1), mode="nearest")
bq = median_filter(bq, size=(5, 1, 1), mode="nearest")
jp, bp, bq = lpf(jp, 6.0), lpf(bp, 6.0), lpf(bq, 6.0)
bq /= np.linalg.norm(bq, axis=-1, keepdims=True)

# 手腕归零: 同时修正手部 body 位置(绕腕关节)是不可能的, 只改关节角
jp[:, WRIST] = 0.0

# ---------- 3. 速度(训练池约定: 差分 + 截断) ----------
jvel = np.clip(np.gradient(jp, axis=0) * fps, -16.0, 16.0)
blin = np.clip(np.gradient(bp, axis=0) * fps, -3.0, 3.0)
bang = np.zeros((T, NB, 3))
for b in range(NB):
    q = bq[:, b, :]
    xyzw = np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], -1)
    r = Rot.from_quat(xyzw)
    rv = (r[1:] * r[:-1].inv()).as_rotvec() * fps
    bang[:-1, b] = rv
    bang[-1, b] = bang[-2, b]
bang = np.clip(bang, -16.0, 16.0)

print("最终: 关节 %.1f rad/s | body线 %.2f m/s | body角 %.1f rad/s  (训练池 16.0 / 2.38 / 10.2)"
      % (np.abs(jvel).max(), np.abs(blin).max(), np.abs(bang).max()))
print("关节速度均值 %.2f (原为 0)" % np.abs(jvel).mean())

os.makedirs(DST, exist_ok=True)
np.savez(f"{DST}/new_dance.npz",
         joint_pos=jp.astype(np.float32), joint_vel=jvel.astype(np.float32),
         body_pos_w=bp.astype(np.float32), body_quat_w=bq.astype(np.float32),
         body_lin_vel_w=blin.astype(np.float32), body_ang_vel_w=bang.astype(np.float32),
         fps=np.asarray(d["fps"]), input_fps=np.asarray(d["input_fps"]),
         joint_names=np.asarray([str(x) for x in d["joint_names"]]),
         body_names=np.asarray(names_b), source=np.asarray(d["source"]))
print("saved", DST)
