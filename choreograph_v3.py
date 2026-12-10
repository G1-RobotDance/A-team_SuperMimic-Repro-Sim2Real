import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R

NPZ_DIR = Path("./dance_compose/npz")
OUT_DIR = Path("./dance_compose")

FRONT_DEG = -90.0
SEG_LEN = 250
BLEND = 15
MAX_JUMP = 1.0
MAX_JOINT_ABS = 3.0
ANCHOR_YAW_RANGE_LIMIT = 130.0

# v3 编排：新增 小跳跃(hiphop@19) / 弯腰(mirotic_part4@155) / 下蹲(raise@460)
SEG_ORDER = [
    "kaitian",
    "hiphop",            # 小跳跃(收腿跳)
    "mirotic_part4",     # 弯腰(前倾)
    "tangjiao",
    "qunqing_crop30",    # 下蹲(马步半蹲，姿态标准)
    "val3",              # 侧踢(抬腿)
    "mirotic_part1",     # 高抬腿
    "val5",
    "lunba_crop",        # 收尾亮相
]

ANCHOR = {
    "hiphop": 19,
    "mirotic_part4": 155,
    "qunqing_crop30": 1052,
    "val3": 596,
    "mirotic_part1": 118,
}

SEG_LEN_MAP = {
    "val3": 220,
    "mirotic_part1": 150,
    "qunqing_crop30": 250,
    "mirotic_part4": 220,
    "hiphop": 220,
}

# 每段 z 范围 (z_lo, z_hi, mean_lo)
SEG_Z = {
    "qunqing_crop30": (0.55, 1.05, 0.60),
    "hiphop": (0.62, 1.10, 0.66),
    "mirotic_part4": (0.62, 1.10, 0.66),
}

# 强制窗口起点（段首跳跃等动作要完整保留，不能被接缝 blend 稀释）
SEG_START = {
    "hiphop": 0,
}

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


def quat_nlerp(qa, qb, alpha):
    dot = np.sum(qa*qb, axis=-1, keepdims=True)
    qb = np.where(dot < 0, -qb, qb)
    out = (1-alpha)*qa + alpha*qb
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def root_yaw_unwrap(seg):
    q = seg["body_quat_w"][:, 0, [1, 2, 3, 0]]
    return np.unwrap(R.from_quat(q).as_euler("xyz")[:, 2])


def rotate_xy(vec, theta):
    v = np.asarray(vec, dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    out = v.copy()
    out[..., 0] = v[..., 0]*c - v[..., 1]*s
    out[..., 1] = v[..., 0]*s + v[..., 1]*c
    return out


def rotate_segment_yaw(seg, theta):
    out = {}
    q_theta = np.array([np.cos(theta/2), 0.0, 0.0, np.sin(theta/2)])
    out["body_quat_w"] = quat_mul(np.broadcast_to(q_theta, seg["body_quat_w"].shape), seg["body_quat_w"])
    out["body_pos_w"] = rotate_xy(seg["body_pos_w"], theta)
    out["body_lin_vel_w"] = rotate_xy(seg["body_lin_vel_w"], theta)
    out["body_ang_vel_w"] = rotate_xy(seg["body_ang_vel_w"], theta)
    out["joint_pos"] = seg["joint_pos"]
    out["joint_vel"] = seg["joint_vel"]
    return out


def translate_segment(seg, t):
    out = {k: v for k, v in seg.items()}
    out["body_pos_w"] = seg["body_pos_w"] + t[None, None, :]
    return out


def healthy_window_mask(seg, z_lo, z_hi):
    jp = seg["joint_pos"]
    z = seg["body_pos_w"][:, 0, 2]
    dj = np.abs(np.diff(jp, axis=0)).max(axis=1)
    bad = (z < z_lo) | (z > z_hi) | (np.abs(jp).max(axis=1) > MAX_JOINT_ABS)
    bad_dj = np.concatenate([[False], dj > MAX_JUMP])
    return ~(bad | bad_dj)


def pick_window(seg, length, target_jp=None, target_yaw=None, anchor=None, z_cfg=None):
    T = len(seg["joint_pos"])
    if T < length + 1:
        return None, -1e9
    if z_cfg is not None:
        z_lo, z_hi, mean_lo = z_cfg
    elif anchor is not None:
        z_lo, z_hi, mean_lo = 0.52, 1.08, 0.56
    else:
        z_lo, z_hi, mean_lo = 0.62, 0.95, 0.66
    good = healthy_window_mask(seg, z_lo=z_lo, z_hi=z_hi)
    yaw = root_yaw_unwrap(seg)
    best_s, best_score = None, -1e9
    for s in range(0, T - length, 5):
        if not good[s:s+length].all():
            continue
        if anchor is not None and not (s <= anchor < s + length - BLEND):
            continue
        if anchor is not None:
            win_yaw = yaw[s:s+length]
            if np.degrees(win_yaw.max() - win_yaw.min()) > ANCHOR_YAW_RANGE_LIMIT:
                continue
        mean_z = seg["body_pos_w"][s:s+length, 0, 2].mean()
        if not (mean_lo <= mean_z <= 0.92):
            continue
        score = 0.0
        if target_jp is not None:
            w = np.ones(29); w[0:12] = 2.0
            d_pose = np.linalg.norm((seg["joint_pos"][s] - target_jp) * w)
            score -= d_pose * 2.0
        if target_yaw is not None:
            dy = abs((yaw[s] - target_yaw + np.pi) % (2*np.pi) - np.pi)
            score -= dy * 1.0
        score += 0.15 * (1 - abs(s - (T-length)/2) / max(T, 1))
        if score > best_score:
            best_score, best_s = score, s
    return best_s, best_score


def slice_segment(seg, s, length):
    return {k: seg[k][s:s+length] for k in KEYS}


def blend(tail, head, n):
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


def build_dance():
    parts = []
    prev_end = None
    for name in SEG_ORDER:
        p = NPZ_DIR / (name + ".npz")
        if not p.exists():
            print("MISS", p)
            continue
        seg = {k: np.load(p, allow_pickle=True)[k] for k in KEYS}
        median_yaw = float(np.median(root_yaw_unwrap(seg)))
        theta = np.radians(FRONT_DEG) - median_yaw
        seg = rotate_segment_yaw(seg, theta)
        tjp = prev_end["jp"] if prev_end else None
        tyaw = prev_end["yaw"] if prev_end else None
        anchor = ANCHOR.get(name)
        seg_len = SEG_LEN_MAP.get(name, SEG_LEN)
        z_cfg = SEG_Z.get(name)
        if name in SEG_START:
            s, score = SEG_START[name], 0.0
        else:
            s, score = pick_window(seg, seg_len, tjp, tyaw, anchor, z_cfg)
        if s is None:
            print(f"{name}: no healthy window, skip")
            continue
        win = slice_segment(seg, s, seg_len)
        if prev_end is not None:
            p0 = win["body_pos_w"][0, 0].copy()
            t = prev_end["pos"].copy() - p0[:2]
            t = np.array([t[0], t[1], 0.0])
            win = translate_segment(win, t)
        if prev_end is not None:
            yaw0 = _yaw_of_q(win["body_quat_w"][0, 0])
            dyaw = abs((yaw0 - prev_end["yaw"] + np.pi) % (2*np.pi) - np.pi)
            dj = np.linalg.norm(win["joint_pos"][0] - prev_end["jp"])
            print(f"{name:16s} start={s:4d} score={score:6.1f} seam dyaw={np.degrees(dyaw):5.1f}deg dj={dj:4.2f}")
        else:
            print(f"{name:16s} start={s:4d} score={score:6.1f}")
        if parts:
            tail = parts.pop()
            merged = blend(tail, win, BLEND)
            body = {k: np.concatenate([tail[k][:-BLEND], merged[k], win[k][BLEND:]], axis=0) for k in KEYS}
            parts.append(body)
        else:
            parts.append(win)
        last = parts[-1]
        prev_end = {
            "jp": last["joint_pos"][-1].copy(),
            "yaw": _yaw_of_q(last["body_quat_w"][-1, 0]),
            "pos": last["body_pos_w"][-1, 0, :2].copy(),
        }
    return parts[-1]


def _yaw_of_q(q_wxyz):
    q = q_wxyz[[1, 2, 3, 0]]
    return R.from_quat(q).as_euler("xyz")[2]


def save(dance, out_name):
    z = {}
    for k in KEYS:
        z[k] = dance[k]
    z["fps"] = np.array(50.0)
    z["input_fps"] = np.array(50.0)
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
    dance = build_dance()
    save(dance, "dance_choreo_v3")
    print("DONE")
