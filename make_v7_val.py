"""把编排好的 v7 舞蹈重建成合格验证集 npz（复用 G1 FK + 速度反推，同 make_v6_val.py）。"""
import sys
from pathlib import Path
import numpy as np

SRC_ROOT = "../ljy_Demo/supermimic/NJU-SuperMimic"
sys.path.insert(0, SRC_ROOT + "/src")

from supermimic.data.motion_convert import (  # noqa: E402
    G1_JOINT_NAMES,
    ResampledMotion,
    _so3_derivative,
    forward_kinematics,
    load_g1_model,
)

SRC = Path("./dance_compose/dance_choreo_v7_slow60.npz")
DST_DIR = Path("./data/npz/val_new_velclip")
DST = DST_DIR / "dance_v7.npz"

FPS = 50.0
dt = 1.0 / FPS

z = np.load(SRC, allow_pickle=True)
root_pos = np.asarray(z["body_pos_w"])[:, 0, :].astype(np.float64)
root_quat = np.asarray(z["body_quat_w"])[:, 0, :].astype(np.float64)
joint_pos = np.asarray(z["joint_pos"]).astype(np.float64)
T = len(joint_pos)

joint_vel = np.gradient(joint_pos, dt, axis=0)
root_lin_vel = np.gradient(root_pos, dt, axis=0)
root_ang_vel = _so3_derivative(root_quat, dt)

motion = ResampledMotion(
    fps=FPS, root_pos=root_pos, root_quat=root_quat, joint_pos=joint_pos,
    root_lin_vel_w=root_lin_vel, root_ang_vel_w=root_ang_vel, joint_vel=joint_vel,
)

model = load_g1_model()
bodies = forward_kinematics(model, motion)

body_names = np.array(bodies.body_names)
assert body_names[0] == "pelvis", body_names[:5]
print("body_names[:8] =", list(body_names[:8]))

for k, a in [("joint_vel", joint_vel), ("root_lin_vel", root_lin_vel), ("root_ang_vel", root_ang_vel)]:
    print(f"{k}: absmean={np.abs(a).mean():.3f} max={np.abs(a).max():.2f}")
print(f"body_ang_vel_w: max={np.abs(bodies.ang_vel_w).max():.2f}")

DST_DIR.mkdir(parents=True, exist_ok=True)
np.savez(
    DST,
    fps=np.array(FPS),
    joint_pos=joint_pos.astype(np.float32),
    joint_vel=joint_vel.astype(np.float32),
    body_pos_w=bodies.pos_w.astype(np.float32),
    body_quat_w=bodies.quat_w.astype(np.float32),
    body_lin_vel_w=bodies.lin_vel_w.astype(np.float32),
    body_ang_vel_w=bodies.ang_vel_w.astype(np.float32),
    joint_names=np.array(G1_JOINT_NAMES),
    body_names=body_names,
)
print("saved", DST, "frames", T, f"({T/FPS:.1f}s)")
