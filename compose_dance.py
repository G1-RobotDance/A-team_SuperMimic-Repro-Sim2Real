"""把已有的 G1 舞蹈动作 NPZ 拼成一套完整 40 秒舞蹈（自动筛选健康片段版）。

核心思路：
1. 自动扫描每段的每个候选窗口，只在 root 高度正常（0.62~0.95m）、
   关节角变化平缓的区间截取 —— 避免选到下蹲/趴地动作（上一版摔倒的根因）
2. 每段做刚体对齐：把本段开头平移+旋转到上一段末尾的位姿，
   这样参考轨迹不会在接缝处跳变几米
3. 接缝处 0.4 秒交叉淡化：关节角线性插值、四元数 nlerp、
   位置线性插值、速度线性插值，让关节角/位置连续

输出 40 秒 NPZ，可直接喂 render_video.py 用模型 rollout。
"""

import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

NPZ_ROOT = Path("../ljy_Demo/supermimic/NJU-SuperMimic/data/npz")
OUT_DIR = Path("./dance_compose")

KEYS = ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
        "body_lin_vel_w", "body_ang_vel_w"]

# 舞蹈片段池（从中各取一段健康窗口）
CLIP_POOL = [
    ("g1_dance_drift", "hiphop"),
    ("g1_dance_drift", "mirotic_part1"),
    ("g1_dance_drift", "mirotic_part2"),
    ("g1_dance_drift", "mirotic_part3"),
    ("g1_dance_drift", "mirotic_part4"),
    ("g1_dance_drift", "qunqing_crop30"),
    ("g1_dance_drift", "raise"),
    ("val_new",        "tangjiao"),
    ("val_new2",       "kaitian"),
    ("val_new5",       "val5"),
    ("val_new6f",      "val6f"),
    ("val_new6vo",     "val6vo"),
]
CLIP_LEN = 267   # 每段帧数
N_CLIPS = 8
BLEND = 20       # 接缝淡化帧数 = 0.4 秒 @50fps

# 健康窗口筛选标准
Z_MIN, Z_MAX = 0.62, 0.95          # root 高度范围（站立）
MAX_JUMP = 0.35                    # 单帧关节角跳变上限（rad）
MAX_JOINT_ABS = 2.6                # 关节角绝对值上限（避免极限扭转）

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


def pick_healthy_window(data, length, forbidden=()):
    """在数据里挑一个健康的连续窗口，返回起始帧。

    打分：优先 root 高度接近 0.78m、低关节角跳变、远离已用片段。
    """
    jp = data["joint_pos"]
    z = data["body_pos_w"][:, 0, 2]
    dj = np.abs(np.diff(jp, axis=0)).max(axis=1)
    T = len(jp)
    if T < length + 1:
        return None, -1e9

    # 逐帧坏点标记
    bad = (z < Z_MIN) | (z > Z_MAX) | (np.abs(jp).max(axis=1) > MAX_JOINT_ABS)
    bad_dj = dj > MAX_JUMP
    # 累积坏点前缀和，用于快速统计窗口内坏点
    cs_bad = np.concatenate([[0], np.cumsum(bad)])
    cs_dj = np.concatenate([[0], np.cumsum(bad_dj)])
    cs_z = np.concatenate([[0], np.cumsum(z)])

    best_start, best_score = None, -1e9
    # 每 10 帧试一个候选起点
    for s in range(0, T - length, 10):
        e = s + length
        n_bad = cs_bad[e] - cs_bad[s]
        n_dj = cs_dj[e-1] - cs_dj[s]
        if n_bad > 0 or n_dj > 0:      # 有任何坏点直接跳过
            continue
        mean_z = (cs_z[e] - cs_z[s]) / length
        if not (0.66 <= mean_z <= 0.90):
            continue
        # 与已用片段的关节姿态差异（差异大 = 风格多样，但不过分）
        score = 1.0 / (1.0 + abs(mean_z - 0.78)*10)
        for fs in forbidden:
            if fs is not None and abs(s - fs) < 60:
                score -= 0.5
        # 偏好片段中部（避开首尾）
        center_bonus = 1 - abs(s - (T-length)/2) / max(T, 1)
        score += 0.2 * center_bonus
        if score > best_score:
            best_score, best_start = score, s
    return best_start, best_score


def align_rigid(seg, prev_last_pos, prev_last_quat):
    """对齐到上一段末尾：只旋转 yaw（绕竖直轴），保证机器人始终直立。

    上一段末尾的 yaw 作为本段起始朝向；roll/pitch 一律归零，
    因为参考舞蹈里身体的前倾后仰是动作本身，不该被刚体对齐带歪。
    """
    p_cur = seg["body_pos_w"][0, 0].copy()
    q_cur = seg["body_quat_w"][0, 0].copy()

    # 目标朝向 = 上一段末尾的 yaw（roll/pitch 置零）
    e_prev = Rotation.from_quat([prev_last_quat[1], prev_last_quat[2],
                                 prev_last_quat[3], prev_last_quat[0]]).as_euler("xyz")
    target_yaw = e_prev[2]
    q_target = Rotation.from_euler("z", target_yaw).as_quat()  # xyzw
    q_target = np.array([q_target[3], q_target[0], q_target[1], q_target[2]])  # -> wxyz

    # 本段开头的朝向也只取 yaw，避免把该段开头自带的倾斜固化进对齐
    e_cur = Rotation.from_quat([q_cur[1], q_cur[2], q_cur[3], q_cur[0]]).as_euler("xyz")
    q_cur_yaw = Rotation.from_euler("z", e_cur[2]).as_quat()
    q_cur_yaw = np.array([q_cur_yaw[3], q_cur_yaw[0], q_cur_yaw[1], q_cur_yaw[2]])

    dq = quat_mul(q_target, quat_conj(q_cur_yaw))
    rot = Rotation.from_quat(np.array([dq[1], dq[2], dq[3], dq[0]]))

    # 位置：绕竖直轴旋转，xy 平移到上一段末尾，但 z 保持本段自身高度
    # （不继承上一段末尾的 z，否则低高度会传染到下一段导致趴地）
    target = prev_last_pos.copy()
    target[2] = p_cur[2]
    seg["body_pos_w"] = rot.apply(seg["body_pos_w"] - p_cur) + target
    # 朝向：先抵消本段开头的 roll/pitch（直立化），再施加 yaw 对齐
    upright = quat_mul(quat_conj(q_cur), q_cur_yaw)  # 把开头朝向转到纯 yaw
    seg["body_quat_w"] = quat_mul(dq, quat_mul(upright, seg["body_quat_w"]))
    seg["body_lin_vel_w"] = rot.apply(seg["body_lin_vel_w"])
    seg["body_ang_vel_w"] = rot.apply(seg["body_ang_vel_w"])
    return seg


def blend_segments(tail, head, blend):
    out = {}
    alphas = np.linspace(0, 1, blend + 2)[1:-1]
    a = alphas[:, None, None]
    a2 = alphas[:, None]
    for k in KEYS:
        x, y = tail[k][-blend:], head[k][:blend]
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


def concat(parts):
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in KEYS}


def main():
    # 1. 加载所有候选
    candidates = {}
    for sub, name in CLIP_POOL:
        p = NPZ_ROOT / sub / (name + ".npz")
        if not p.exists():
            print("SKIP missing", p)
            continue
        z = np.load(p)
        candidates[name] = {k: z[k] for k in KEYS + META_KEYS if k in z.files}

    # 2. 逐个挑选健康窗口（贪心：选分数最高的，避免重复起点）
    selected = []
    used = set()
    for _ in range(N_CLIPS):
        best = None
        for name, data in candidates.items():
            if name in used:
                continue
            fs = [s for n, _, s, _ in selected if n == name]
            start, score = pick_healthy_window(data, CLIP_LEN, forbidden=())
            if start is None:
                continue
            if best is None or score > best[3]:
                best = (name, data, start, score)
        if best is None:
            print("WARN: 没有更多健康片段，已选", len(selected))
            break
        name, data, start, score = best
        used.add(name)
        seg = {k: data[k][start:start+CLIP_LEN].astype(np.float32).copy() for k in KEYS}
        selected.append((name, seg, start, score))
        print("picked %-18s start%4d score%.3f  z[%.2f,%.2f] mean|dj|%.3f" % (
            name, start, score,
            seg["body_pos_w"][:,0,2].min(), seg["body_pos_w"][:,0,2].max(),
            np.abs(np.diff(seg["joint_pos"],axis=0)).max()))

    # 3. 对齐 + 接缝淡化
    result_parts = [selected[0][1]]
    for i in range(1, len(selected)):
        prev = result_parts[-1]
        seg = selected[i][1]
        prev_last_pos = prev["body_pos_w"][-1, 0].copy()
        prev_last_quat = prev["body_quat_w"][-1, 0].copy()
        align_rigid(seg, prev_last_pos, prev_last_quat)
        trans = blend_segments(prev, seg, BLEND)
        result_parts[-1] = {k: v[:-BLEND] for k, v in prev.items()}
        result_parts.append(trans)
        result_parts.append({k: v[BLEND:] for k, v in seg.items()})

    final = concat(result_parts)
    ref = candidates[selected[0][0]]
    meta = {"fps": np.array([50.0], dtype=np.float32),
            "input_fps": ref.get("input_fps", np.array([30.0], dtype=np.float32)),
            "joint_names": ref["joint_names"],
            "body_names": ref["body_names"],
            "source": np.array("composed healthy clips")}
    np.savez(OUT_DIR / "dance40.npz", **meta, **final)

    n = len(final["joint_pos"])
    dj = np.abs(np.diff(final["joint_pos"], axis=0)).max(axis=1)
    z = final["body_pos_w"][:,0,2]
    print("\n=== 输出 ===")
    print("总帧数 %d = %.2f 秒, 片段 %d 个" % (n, n/50, len(selected)))
    print("root z 范围 [%.2f, %.2f]" % (z.min(), z.max()))
    print("关节角逐帧跳变 max %.3f (p99 %.3f)" % (dj.max(), np.percentile(dj,99)))
    print("saved", OUT_DIR / "dance40.npz")


if __name__ == "__main__":
    main()
