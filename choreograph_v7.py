import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R

NPZ_DIR = Path("./dance_compose/npz")
OUT_DIR = Path("./dance_compose")

FRONT_DEG = -90.0
SEG_LEN = 350
BLEND = 15
MAX_JUMP = 1.0
MAX_JOINT_ABS = 3.0

# v7 编排：选"每帧转向率最低"的 4 段（raise 0.80°/帧、lantingxu 0.97、val5 1.44、mirotic_part4 1.47），
# 从源头把总转向压到 ~1700°（dance_v6 是 2587°、new_dance 是 6228°），配合降速 55%，
# 让机器人（G1）能跟住转向、不累积漂移。速度统一中慢（leg 0.024-0.036）。
SEG_ORDER = [
    "raise",          # 0.80°/帧 净位移0.14 最原地  leg0.036
    "lantingxu_crop", # 0.97°/帧 净位移0.51 原地     leg0.024
    "val5",           # 1.44°/帧 净位移0.47 原地     leg0.030
    "mirotic_part4",  # 1.47°/帧 净位移1.41 偏走位   leg0.033
]
SEG_LEN_MAP = {
    "raise": 350,
    "lantingxu_crop": 350,
    "val5": 340,
    "mirotic_part4": 350,
}

# 立正结尾参数（延长 hold 让机器人充分立正，z 对齐 G1 qpos0=0.793）
STAND_BLEND = 60
STAND_HOLD = 120
STAND_Z = 0.79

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


def pick_window(seg, length, target_jp=None, target_yaw=None):
    T = len(seg["joint_pos"])
    if T < length + 1:
        return None, -1e9
    z_lo, z_hi, mean_lo = 0.62, 0.95, 0.66
    good = healthy_window_mask(seg, z_lo=z_lo, z_hi=z_hi)
    yaw = root_yaw_unwrap(seg)
    best_s, best_score = None, -1e9
    for s in range(0, T - length, 5):
        if not good[s:s+length].all():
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
        win_xy = seg["body_pos_w"][s:s+length, 0, :2]
        net = float(np.linalg.norm(win_xy[-1] - win_xy[0]))
        score -= net * 0.8
        # 转向惩罚：优先选段内转向小的窗口
        win_turn = float(np.sum(np.abs(np.diff(yaw[s:s+length]))))
        score -= win_turn * 0.15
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


def _yaw_of_q(q_wxyz):
    q = q_wxyz[[1, 2, 3, 0]]
    return R.from_quat(q).as_euler("xyz")[2]


def make_stand_end(prev):
    nb, nj = 30, 29
    T = STAND_BLEND + STAND_HOLD
    jp = np.zeros((T, nj))
    jv = np.zeros((T, nj))
    bp = np.zeros((T, nb, 3))
    bq = np.zeros((T, nb, 4))
    blv = np.zeros((T, nb, 3))
    bav = np.zeros((T, nb, 3))
    q_xyzw = R.from_euler("z", [np.radians(FRONT_DEG)]).as_quat()
    q_stand = q_xyzw[[3, 0, 1, 2]]
    alphas = np.linspace(0, 1, STAND_BLEND + 1)[1:]
    for i, a in enumerate(alphas):
        jp[i] = prev["jp"] * (1 - a)
        bp[i, :, 0] = prev["root_xy"][0]
        bp[i, :, 1] = prev["root_xy"][1]
        bp[i, :, 2] = prev["root_z"] * (1 - a) + STAND_Z * a
        bq[i, :, :] = quat_nlerp(prev["root_quat"], q_stand, a)
    for i in range(STAND_BLEND, T):
        bp[i, :, 0] = prev["root_xy"][0]
        bp[i, :, 1] = prev["root_xy"][1]
        bp[i, :, 2] = STAND_Z
        bq[i, :, :] = q_stand
    return {
        "joint_pos": jp, "joint_vel": jv,
        "body_pos_w": bp, "body_quat_w": bq,
        "body_lin_vel_w": blv, "body_ang_vel_w": bav,
    }


def build_dance():
    parts = []
    prev_end = None
    total_turn = 0.0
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
        seg_len = SEG_LEN_MAP.get(name, SEG_LEN)
        s, score = pick_window(seg, seg_len, tjp, tyaw)
        if s is None:
            print(f"{name}: no healthy window, skip")
            continue
        win = slice_segment(seg, s, seg_len)
        win_turn = float(np.degrees(np.sum(np.abs(np.diff(root_yaw_unwrap(win))))))
        total_turn += win_turn
        if prev_end is not None:
            p0 = win["body_pos_w"][0, 0].copy()
            t = prev_end["pos"].copy() - p0[:2]
            t = np.array([t[0], t[1], 0.0])
            win = translate_segment(win, t)
            yaw0 = _yaw_of_q(win["body_quat_w"][0, 0])
            dyaw = abs((yaw0 - prev_end["yaw"] + np.pi) % (2*np.pi) - np.pi)
            dj = np.linalg.norm(win["joint_pos"][0] - prev_end["jp"])
            net = float(np.linalg.norm(win["body_pos_w"][-1, 0, :2] - win["body_pos_w"][0, 0, :2]))
            print(f"{name:16s} start={s:4d} score={score:6.1f} turn={win_turn:5.0f}deg seam_dyaw={np.degrees(dyaw):5.1f}deg dj={dj:4.2f} net={net:4.2f}m")
        else:
            print(f"{name:16s} start={s:4d} score={score:6.1f} turn={win_turn:5.0f}deg")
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

    dance = parts[-1]
    prev = {
        "jp": dance["joint_pos"][-1].copy(),
        "root_xy": dance["body_pos_w"][-1, 0, :2].copy(),
        "root_z": float(dance["body_pos_w"][-1, 0, 2]),
        "root_quat": dance["body_quat_w"][-1, 0].copy(),
    }
    stand = make_stand_end(prev)
    merged = blend(dance, stand, BLEND)
    final = {k: np.concatenate([dance[k][:-BLEND], merged[k], stand[k][BLEND:]], axis=0) for k in KEYS}

    # 总转向统计
    full_turn = float(np.degrees(np.sum(np.abs(np.diff(root_yaw_unwrap(final))))))
    print(f"\n=== v7 总转向 = {full_turn:.0f}° (4段累加 {total_turn:.0f}°) ===")
    print(f"   对照: dance_v6=2587°  new_dance=6228°")
    print(f"stand end appended: blend={STAND_BLEND} hold={STAND_HOLD} z={STAND_Z}")
    return final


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
    save(dance, "dance_choreo_v7")
    print("DONE")
