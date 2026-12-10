"""Render a G1 motion NPZ as a BLUE reference-style robot (no policy, no reward).

The blue figure in the validation videos is exactly the motion reference
(GVHMR -> GMR retargeted onto G1) dyed with GHOST_RGBA. This script renders
that reference directly, so the motion is the elegant human dance itself,
not the stiff policy imitation (white solid robot).

Robot geoms are dyed blue, floor keeps its checker material, camera is locked
and smoothly follows the root. Run headless with MUJOCO_GL=egl.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys
import argparse
import numpy as np
import mujoco
import imageio.v2 as imageio

sys.path.insert(0, "../ljy_Demo/supermimic/NJU-SuperMimic/scripts")
from render_video import build_scene

BLUE = (0.30, 0.55, 1.00, 1.00)  # solid blue for viewing (ghost was 0.35/0.6/1.0 alpha .35)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--test-frames", type=int, default=0, help=">0 = only render first N frames")
    ap.add_argument("--lock-root", action="store_true", help="zero out root xy so robot dances in place")
    ap.add_argument("--upright", action="store_true", help="strip root roll/pitch, keep yaw only (fix leaning during turns)")
    ap.add_argument("--max-tilt", type=float, default=0.0, help="when --upright, clamp residual tilt to this deg (0=fully upright)")
    ap.add_argument("--face-front", action="store_true", help="lock root yaw to face the camera (yaw=0 at azimuth=150)")
    ap.add_argument("--zero-body-yaw", action="store_true", help="also zero hip/waist yaw joints (0-based joint idx 2,8,12) so torso can't turn away")
    ap.add_argument("--face-sway", type=float, default=0.0, help="deg of gentle yaw sway around front (0=fully locked)")
    ap.add_argument("--anchor", type=float, default=1.0, help="scale root xy motion (0=in place, 1=original)")
    ap.add_argument("--cam-static", action="store_true", help="lock camera lookat to a fixed point (no follow shake)")
    ap.add_argument("--azimuth", type=float, default=150.0)
    ap.add_argument("--elevation", type=float, default=-15.0)
    ap.add_argument("--distance", type=float, default=3.2)
    args = ap.parse_args()

    z = np.load(args.npz)
    root_pos = z["body_pos_w"][:, 0, :].astype(np.float64)
    root_quat = z["body_quat_w"][:, 0, :].astype(np.float64)  # wxyz
    joints = z["joint_pos"].astype(np.float64)
    N = len(joints)
    src_fps = float(np.asarray(z["fps"]).ravel()[0]) if "fps" in z else 50.0

    print(f"frames={N} src_fps={src_fps}")
    print(f"root x[{root_pos[:,0].min():.2f},{root_pos[:,0].max():.2f}] "
          f"y[{root_pos[:,1].min():.2f},{root_pos[:,1].max():.2f}] "
          f"z[{root_pos[:,2].min():.2f},{root_pos[:,2].max():.2f}]")

    if args.lock_root:
        root_pos = root_pos.copy()
        root_pos[:, :2] -= root_pos[0, :2]  # keep relative motion, anchor start at origin

    if args.upright:
        # GMR writes the dancer's whole-body lean into the root quaternion;
        # applying that to G1's free joint tips the ENTIRE robot over on turns.
        # Keep only yaw (heading); body lean stays in the spine/waist joints.
        from scipy.spatial.transform import Rotation
        q_xyzw = np.stack([root_quat[:, 1], root_quat[:, 2], root_quat[:, 3], root_quat[:, 0]], -1)
        yaw = Rotation.from_quat(q_xyzw).as_euler("xyz")[:, 2]  # continuous-ish yaw
        # optional: allow a small residual lean, capped at max_tilt
        if args.max_tilt > 0:
            eul = Rotation.from_quat(q_xyzw).as_euler("xyz")
            lim = np.radians(args.max_tilt)
            eul[:, 0] = np.clip(eul[:, 0], -lim, lim)
            eul[:, 1] = np.clip(eul[:, 1], -lim, lim)
            q_new = Rotation.from_euler("xyz", eul).as_quat()
        else:
            q_new = Rotation.from_euler("z", yaw[:, None]).as_quat()  # xyzw, roll=pitch=0
        root_quat = np.stack([q_new[:, 3], q_new[:, 0], q_new[:, 1], q_new[:, 2]], -1)  # -> wxyz
        print(f"upright: root roll/pitch stripped (max_tilt={args.max_tilt} deg)")

    if args.anchor < 1.0:
        root_pos = root_pos.copy()
        c = root_pos[0, :2]
        root_pos[:, :2] = c + (root_pos[:, :2] - c) * args.anchor
        print(f"anchor: root xy scaled by {args.anchor}")

    if args.zero_body_yaw:
        joints = joints.copy()
        for idx in (2, 8, 12):  # left_hip_yaw, right_hip_yaw, waist_yaw (0-based in 29-d joint_pos)
            joints[:, idx] = 0.0
        print("zero-body-yaw: hip/waist yaw joints zeroed")

    if args.face_front:
        from scipy.spatial.transform import Rotation
        if args.face_sway > 0:
            # keep a gentle left-right sway but never turn the back to camera
            q_xyzw = np.stack([root_quat[:, 1], root_quat[:, 2], root_quat[:, 3], root_quat[:, 0]], -1)
            eul = Rotation.from_quat(q_xyzw).as_euler("xyz")
            yaw = eul[:, 2]
            yaw = np.unwrap(yaw)
            yaw = yaw - yaw[0]
            yaw = np.clip(yaw, -np.radians(args.face_sway), np.radians(args.face_sway))
            q_new = Rotation.from_euler("z", yaw[:, None]).as_quat()
        else:
            q_new = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (N, 1))  # xyzw identity -> yaw 0
        root_quat = np.stack([q_new[:, 3], q_new[:, 0], q_new[:, 1], q_new[:, 2]], -1)  # -> wxyz
        print(f"face-front: yaw locked to camera (sway={args.face_sway} deg)")

    qpos = np.concatenate([root_pos, root_quat, joints], axis=-1)  # (N,36)

    model = build_scene(args.width, args.height)
    nblue = 0
    for i in range(model.ngeom):
        if model.geom_bodyid[i] > 0:  # worldbody (floor) has bodyid 0
            model.geom_rgba[i] = BLUE
            model.geom_matid[i] = -1
            nblue += 1
    print(f"dyed {nblue} robot geoms blue")

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    d = mujoco.MjData(model)
    assert model.nq == qpos.shape[1], (model.nq, qpos.shape[1])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = args.azimuth, args.elevation
    cam.distance = args.distance

    stride = max(int(round(src_fps / args.fps)), 1)
    out_fps = src_fps / stride
    indices = list(range(0, N, stride))
    if args.test_frames > 0:
        indices = indices[:args.test_frames]

    if args.cam_static:
        # Center on the whole trajectory (not frame 0), so the robot stays framed
        # when its root motion is restored instead of anchored at the start.
        center_xy = np.median(root_pos[:, :2], axis=0)
        fixed = np.array([center_xy[0], center_xy[1], 0.85])
        print(f"cam-static: lookat fixed at {fixed.round(2).tolist()}")
    look = None
    writer = imageio.get_writer(args.out, fps=out_fps, codec="libx264", quality=8,
                                macro_block_size=8,
                                ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    for t in indices:
        d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, d)
        if args.cam_static:
            cam.lookat[:] = fixed
        else:
            target = qpos[t, :3].copy()
            target[2] = 0.85
            look = target if look is None else 0.85 * look + 0.15 * target
            cam.lookat[:] = look
        renderer.update_scene(d, camera=cam)
        writer.append_data(renderer.render())
    writer.close()
    renderer.close()
    print("saved", args.out, "frames", len(indices), "fps", round(out_fps, 2))


if __name__ == "__main__":
    main()
