"""忠实编排蓝色舞蹈：每段一个恒定旋转 + 姿态匹配切口 + 接缝平滑过渡。

核心原则（回退上一版"飞雷神"错误）：
1. 朝向只在编排阶段做 —— 对每段施加【一个恒定角度】的 yaw 刚体旋转，
   让该段的"主朝向"面向镜头。恒定旋转不产生任何额外速度，绝不瞬移。
2. 渲染阶段不再做任何逐帧朝向/轨迹修改（render_blue_motion.py 已回退）。
3. 切口用"姿态匹配"挑选：下一段的开头尽量贴近上一段末尾的关节姿态与朝向。
4. 接缝处做交叉淡化（关节角线性、四元数 nlerp、位置/速度线性），保证平滑。

数据字段（GVHMR→GMR 重定向到 G1 的 NPZ）：
  joint_pos (T,29) 局部关节角 / joint_vel (T,29)
  body_pos_w (T,30,3) / body_quat_w (T,30,4) wxyz
  body_lin_vel_w (T,30,3) / body_ang_vel_w (T,30,3)
  root = body 0。
"""

import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R

NPZ_DIR = Path("./dance_compose/npz")
OUT_DIR = Path("./dance_compose")

# —— 编排配置 ——
FRONT_DEG = -90.0            # az=90 时镜头正脸方向（front = azimuth - 180）
SEG_LEN = 250                # 每段帧数（50fps 下 5 秒）
BLEND = 25                   # 接缝淡化帧数（0.5 秒）
Z_MIN, Z_MAX = 0.62, 0.95    # root 高度健康区间（站立，避开下蹲/趴地）
MAX_JUMP = 1.0               # 单帧关节角跳变上限（rad）；0.35 会把快舞误判，真 glitch 才 >1.0
MAX_JOINT_ABS = 2.6          # 关节角绝对值上限

# 段顺序（依据缩略图逐段看过后确定：正脸稳、腿自然、无异常的做主段）
# 抬腿亮点：val3(侧踢,峰值409) 与 mirotic_part1(高抬腿跨步,峰值118) 分散在中/后段
SEG_ORDER = [
    "kaitian",        # 开场：爵士街舞，转身仅91°，正脸稳
    "mirotic_part2",  # 街舞 breaking，115°
    "tangjiao",       # 机械舞，86°
    "val3",           # 抬腿①：侧踢（右腿离地），峰值 frame 409
    "mirotic_part3",  # 街舞，86°
    "mirotic_part1",  # 抬腿②：高抬腿跨步（膝盖近水平），峰值 frame 118
    "val5",           # 街舞自由，122°
    "lunba_crop",     # 收尾：爵士，424°但正脸偏侧自然，关节幅度干净(≤129°)
]

# 抬腿峰值锚定：段名 -> 峰值帧索引（在原始 NPZ 内，旋转不变帧序）
# pick_window 会强制让窗口包含该帧，确保抬腿动作不被姿态匹配"绕开"
ANCHOR = {
    "val3": 596,           # 侧踢峰值（hip_roll 外展，一次完整抬腿-侧踢-收腿）
    "mirotic_part1": 118,  # 高抬腿跨步峰值（膝盖近水平）
}

# 每段窗口长度覆盖（默认 SEG_LEN=250）。抬腿段用短窗口，避开段内后续转身
SEG_LEN_MAP = {
    "val3": 220,           # 侧踢段稍短
    "mirotic_part1": 150,  # 高抬腿跨步段：短窗口只取抬腿+未转身的前段
}

# 锚定段窗口内朝向摆动上限（deg）：中位数对齐后最大偏离 = range/2
# mirotic_part1 是连续转身段，整段 range 427°，必须限制窗口内 range 才不转背
ANCHOR_YAW_RANGE_LIMIT = 130.0

KEYS = ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
        "body_lin_vel_w", "body_ang_vel_w"]
META_KEYS = ["fps", "input_fps", "joint_names", "body_names", "source"]


def quat_mul(q1, q2):
    w1, x1, y1, z1 = np.moveaxis(q1, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(q2, -1, 0)
    return np.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], axis=-1)


def quat_conj(q):
    q = np.asarray(q).copy()
    q[..., 1:] *= -1
    return q


def quat_nlerp(qa, qb, alpha):
    dot = np.sum(qa*qb, axis=-1, keepdims=True)
    qb = np.where(dot < 0, -qb, qb)
    out = (1-alpha)*qa + alpha*qb
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def root_yaw_unwrap(seg):
    """root(body0) 的连续 yaw（rad）"""
    q = seg["body_quat_w"][:, 0, [1, 2, 3, 0]]  # wxyz -> xyzw
    return np.unwrap(R.from_quat(q).as_euler("xyz")[:, 2])


def rotate_xy(vec, theta):
    """把 (...,2) 或 (...,3) 的向量绕 z 轴旋转 theta（恒定角）"""
    v = np.asarray(vec, dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    out = v.copy()
    out[..., 0] = v[..., 0]*c - v[..., 1]*s
    out[..., 1] = v[..., 0]*s + v[..., 1]*c
    return out


def rotate_segment_yaw(seg, theta):
    """对整段施加【恒定】yaw 旋转 theta：朝向+位置+速度一起转，关节角不动。"""
    out = {}
    # 朝向：q_theta ⊗ q_old（wxyz）
    q_theta = np.array([np.cos(theta/2), 0.0, 0.0, np.sin(theta/2)])
    out["body_quat_w"] = quat_mul(np.broadcast_to(q_theta, seg["body_quat_w"].shape),
                                  seg["body_quat_w"])
    # 位置/速度：绕 z 轴转 xy
    out["body_pos_w"] = rotate_xy(seg["body_pos_w"], theta)
    out["body_lin_vel_w"] = rotate_xy(seg["body_lin_vel_w"], theta)
    out["body_ang_vel_w"] = rotate_xy(seg["body_ang_vel_w"], theta)
    # 关节角不动（局部量，旋转不变）
    out["joint_pos"] = seg["joint_pos"]
    out["joint_vel"] = seg["joint_vel"]
    return out


def translate_segment(seg, t):
    """平移整段位置（z 分量独立，不继承上段低高度）。"""
    out = {k: v for k, v in seg.items()}
    out["body_pos_w"] = seg["body_pos_w"] + t[None, None, :]
    return out


def healthy_window_mask(seg, z_lo=Z_MIN, z_hi=Z_MAX):
    jp = seg["joint_pos"]
    z = seg["body_pos_w"][:, 0, 2]
    dj = np.abs(np.diff(jp, axis=0)).max(axis=1)
    bad = (z < z_lo) | (z > z_hi) | (np.abs(jp).max(axis=1) > MAX_JOINT_ABS)  # (T,)
    bad_dj = np.concatenate([[False], dj > MAX_JUMP])  # (T,) 与 jp 对齐
    return ~(bad | bad_dj)


def pick_window(seg, length, target_jp=None, target_yaw=None, anchor=None):
    """选一个健康窗口起点；有 target 时做姿态+朝向匹配；有 anchor 时强制窗口包含该帧。"""
    T = len(seg["joint_pos"])
    if T < length + 1:
        return None, -1e9
    # 抬腿锚定段放宽 z 上下限：抬腿/跨步时重心下沉或短暂跳起都算正常
    if anchor is not None:
        z_lo, z_hi, mean_lo = 0.52, 1.08, 0.56
    else:
        z_lo, z_hi, mean_lo = Z_MIN, Z_MAX, 0.66
    good = healthy_window_mask(seg, z_lo=z_lo, z_hi=z_hi)
    yaw = root_yaw_unwrap(seg)
    best_s, best_score = None, -1e9
    for s in range(0, T - length, 5):
        if not good[s:s+length].all():
            continue
        # 抬腿峰值锚定：窗口必须覆盖峰值帧，否则抬腿动作会被绕开
        if anchor is not None and not (s <= anchor < s + length):
            continue
        # 锚定段限制窗口内朝向摆动：避免选到段内的连续转身部分
        if anchor is not None:
            win_yaw = yaw[s:s+length]
            if np.degrees(win_yaw.max() - win_yaw.min()) > ANCHOR_YAW_RANGE_LIMIT:
                continue
        mean_z = seg["body_pos_w"][s:s+length, 0, 2].mean()
        if not (mean_lo <= mean_z <= 0.90):
            continue
        score = 0.0
        if target_jp is not None:
            # 姿态匹配：本段开头关节角 vs 上段末尾关节角（重点看腿）
            w = np.ones(29); w[0:12] = 2.0   # 腿加权
            d_pose = np.linalg.norm((seg["joint_pos"][s] - target_jp) * w)
            score -= d_pose * 2.0
        if target_yaw is not None:
            dy = abs((yaw[s] - target_yaw + np.pi) % (2*np.pi) - np.pi)
            score -= dy * 1.0
        # 偏好片段中部（避开首尾）
        score += 0.15 * (1 - abs(s - (T-length)/2) / max(T, 1))
        if score > best_score:
            best_score, best_s = score, s
    return best_s, best_score


def slice_segment(seg, s, length):
    return {k: seg[k][s:s+length] for k in KEYS}


def blend(tail, head, n):
    """接缝交叉淡化：关节角/位置/速度线性，四元数 nlerp。"""
    alphas = np.linspace(0, 1, n+2)[1:-1]
    a = alphas[:, None, None]
    a2 = alphas[:, None]
    out = {}
    for k in KEYS:
        x, y = tail[k][-n:], head[k][:n]
        if k == "body_quat_w":
            merged = np.empty_like(x)
            for b in range(x.shape[1]):
                merged[:, b, :] = quat_nlerp(x[:, b, :], y[:, b, :], alphas[:, None])
            out[k] = merged
        elif x.ndim == 2:
            out[k] = (1-a2)*x + a2*y
        else:
            out[k] = (1-a)*x + a*y
    return out


def build_dance(dry_run=True):
    parts = []
    prev_end = None          # dict: jp, yaw, pos(xy)
    for name in SEG_ORDER:
        p = NPZ_DIR / (name + ".npz")
        if not p.exists():
            print("MISS", p)
            continue
        seg = {k: np.load(p, allow_pickle=True)[k] for k in KEYS}
        # 恒定朝向旋转：整段主朝向转到 FRONT
        median_yaw = float(np.median(root_yaw_unwrap(seg)))
        theta = np.radians(FRONT_DEG) - median_yaw
        seg = rotate_segment_yaw(seg, theta)

        # 选健康窗口（姿态+朝向匹配上段末尾；抬腿段锚定峰值帧）
        tjp = prev_end["jp"] if prev_end else None
        tyaw = prev_end["yaw"] if prev_end else None
        anchor = ANCHOR.get(name)
        seg_len = SEG_LEN_MAP.get(name, SEG_LEN)
        s, score = pick_window(seg, seg_len, tjp, tyaw, anchor)
        if s is None:
            print(f"{name}: no healthy window, skip")
            continue
        win = slice_segment(seg, s, seg_len)
        # 接缝对齐：xy 平移到上段末尾，z 保持自身
        if prev_end is not None:
            p0 = win["body_pos_w"][0, 0].copy()
            t = prev_end["pos"].copy() - p0[:2]
            t = np.array([t[0], t[1], 0.0])
            win = translate_segment(win, t)

        # 报告接缝质量
        if prev_end is not None:
            yaw0 = _yaw_of_q(win["body_quat_w"][0, 0])
            dyaw = abs((yaw0 - prev_end["yaw"] + np.pi) % (2*np.pi) - np.pi)
            dj = np.linalg.norm(win["joint_pos"][0] - prev_end["jp"])
            print(f"{name:16s} start={s:4d} score={score:6.1f} seam dyaw={np.degrees(dyaw):5.1f}deg dj={dj:4.2f}")
        else:
            print(f"{name:16s} start={s:4d} score={score:6.1f}")

        # 拼接（非首段先做接缝 blend）
        if parts:
            tail = parts.pop()
            merged = blend(tail, win, BLEND)
            body = {k: np.concatenate([tail[k][:-BLEND], merged[k], win[k][BLEND:]], axis=0)
                    for k in KEYS}
            parts.append(body)
        else:
            parts.append(win)

        # 记录末尾状态供下一段匹配
        last = parts[-1]
        prev_end = {
            "jp": last["joint_pos"][-1].copy(),
            "yaw": _yaw_of_q(last["body_quat_w"][-1, 0]),
            "pos": last["body_pos_w"][-1, 0, :2].copy(),
        }

    dance = parts[-1]
    return dance


def _yaw_of_q(q_wxyz):
    q = q_wxyz[[1, 2, 3, 0]]
    return R.from_quat(q).as_euler("xyz")[2]


def save(dance, out_name):
    z = {}
    for k in KEYS:
        z[k] = dance[k]
    z["fps"] = np.array(50.0)
    z["input_fps"] = np.array(50.0)
    # 名字沿用第一段的
    first = NPZ_DIR / (SEG_ORDER[0] + ".npz")
    if first.exists():
        src = np.load(first, allow_pickle=True)
        for k in META_KEYS:
            if k in src.files:
                z[k] = src[k]
    out = OUT_DIR / (out_name + ".npz")
    np.savez(out, **z)
    print("saved", out, "frames", len(dance["joint_pos"]))


if __name__ == "__main__":
    dance = build_dance(dry_run=False)
    save(dance, "dance_choreo_v2")
    print("DONE")
