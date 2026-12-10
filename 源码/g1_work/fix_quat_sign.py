"""修复四元数符号跳变导致的角速度假尖峰。

问题：GVHMR / 数据管线输出的 body_quat_w 里，q 和 -q 表示同一旋转，但相邻帧
可能一个用 q 一个用 -q。直接对四元数差分反推角速度时，符号跳变会产生 ~2π/dt
的假角速度（实测 68~87 rad/s，物理上跳舞不可能）。

修法：逐 body 逐帧对齐符号（当前帧与上一帧四元数点积 < 0 就翻号），让轨迹连续，
再用中心差分 rotvec 反推角速度。训练数据只来自训练池 choreo_pool，验证集 new_dance
独立处理，绝不把验证集混进训练池。
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from pathlib import Path

JV, AV, LV = 16.0, 16.0, 3.0  # clip 上限：关节角速度/角速度/线速度


def align_quat_sign(q):
    """对 (T, B, 4) wxyz 四元数逐 body 逐帧对齐符号，保证相邻帧点积 >= 0。"""
    out = q.astype(np.float64).copy()
    T = out.shape[0]
    for t in range(1, T):
        dot = (out[t] * out[t - 1]).sum(-1)  # (B,)
        flip = dot < 0
        out[t][flip] = -out[t][flip]
    return out


def ang_vel_from_aligned(q_aligned, dt):
    """中心差分 rotvec 反推角速度，等价于官方 _so3_derivative，但输入已符号对齐。"""
    qxy = q_aligned[..., [1, 2, 3, 0]]  # wxyz -> xyzw
    rn = R.from_quat(qxy[2:].reshape(-1, 4))
    rp = R.from_quat(qxy[:-2].reshape(-1, 4))
    w = (rn * rp.inv()).as_rotvec().reshape(q_aligned.shape[0] - 2, q_aligned.shape[1], 3)
    return np.concatenate([w[:1], w, w[-1:]], axis=0) / (2.0 * dt)


def add_vel(d, recompute_body_quat=True):
    """给 npz 补速度字段。body_quat_w 先做符号对齐再反推角速度。"""
    out = dict(d)
    dt = 1.0 / float(np.asarray(d["fps"]).reshape(-1)[0])
    if "body_quat_w" in d:
        bq = np.asarray(d["body_quat_w"], np.float64)
        bq_aligned = align_quat_sign(bq)
        out["body_quat_w"] = bq_aligned.astype(np.float32)
        out["body_ang_vel_w"] = ang_vel_from_aligned(bq_aligned, dt)
    if "joint_pos" in d:
        out["joint_vel"] = np.gradient(np.asarray(d["joint_pos"], np.float64), dt, axis=0)
    if "body_pos_w" in d:
        out["body_lin_vel_w"] = np.gradient(np.asarray(d["body_pos_w"], np.float64), dt, axis=0)
    for k, lim in (("joint_vel", JV), ("body_ang_vel_w", AV), ("body_lin_vel_w", LV)):
        if k in out:
            out[k] = np.clip(np.asarray(out[k], np.float32), -lim, lim)
    return out


def main():
    SRC = Path("./data_npz/choreo_pool")
    DST = Path("./data_npz/choreo_pool_vel")
    VAL_SRC = Path("./data/npz/val_new/new_dance.npz")
    VAL_DST = Path("./data/npz/val_new_velclip/new_dance.npz")

    DST.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.npz"))
    print("训练池片段数:", len(files))
    for p in files:
        np.savez(DST / p.name, **add_vel(dict(np.load(p, allow_pickle=True))))

    VAL_DST.parent.mkdir(parents=True, exist_ok=True)
    np.savez(VAL_DST, **add_vel(dict(np.load(VAL_SRC, allow_pickle=True))))

    # ---- 验证尖峰是否消失 ----
    print("\n=== 修复后抽查（训练池第一段 + 验证集） ===")
    for tag, p in [("训练池", DST / files[0].name), ("验证集", VAL_DST)]:
        d = np.load(p, allow_pickle=True)
        for k in ["joint_vel", "body_lin_vel_w", "body_ang_vel_w"]:
            a = np.asarray(d[k])
            print(f"  {tag} {k}: absmean={np.abs(a).mean():.3f} p99={np.percentile(np.abs(a),99):.2f} max={np.abs(a).max():.2f}")


if __name__ == "__main__":
    main()
