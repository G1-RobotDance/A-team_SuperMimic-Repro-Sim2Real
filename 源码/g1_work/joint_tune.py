import numpy as np, os
SRC = "./data/npz/val_new_cut39_tail/new_dance.npz"
REF = "./data_npz/choreo_pool/choreo__dance_choreo.npz"
med = np.median(np.asarray(np.load(REF)["joint_pos"], np.float64), axis=0)
d0 = np.load(SRC)

# joint indices (29): 19-21 left wrist, 26-28 right wrist; 3/9 knees, 18/25 elbows, 16/23 shoulder roll
WRIST = [19, 20, 21, 26, 27, 28]
LIMB = [3, 9, 18, 25, 16, 23]   # knees, elbows, shoulder-roll (NOT waist, NOT root)

def save(dst_dir, jp):
    d = dict(d0)
    d["joint_pos"] = jp.astype(d0["joint_pos"].dtype)
    for k in ["joint_vel", "body_lin_vel_w", "body_ang_vel_w"]:
        if k in d:
            d[k] = np.zeros_like(d[k])
    os.makedirs(dst_dir, exist_ok=True)
    np.savez(dst_dir + "/new_dance.npz", **d)
    print("saved", dst_dir)

# V1: wrist joints -> neutral (0)
jp1 = np.asarray(d0["joint_pos"], np.float64).copy()
jp1[:, WRIST] = 0.0
save("./data/npz/val_new_wrist", jp1)
print("V1 wrist zeroed; before/after absmean",
      round(float(np.abs(np.asarray(d0["joint_pos"], np.float64)[:, WRIST]).mean()), 3),
      "->", round(float(np.abs(jp1[:, WRIST]).mean()), 3))

# V2: knees/elbows/shoulder-roll amplified relative to neutral by 1.15
jp2 = np.asarray(d0["joint_pos"], np.float64).copy()
k = 1.15
jp2[:, LIMB] = med[LIMB] + k * (jp2[:, LIMB] - med[LIMB])
jp2 = np.clip(jp2, -3.0, 3.0)
save("./data/npz/val_new_limb", jp2)
dev_before = np.abs(np.asarray(d0["joint_pos"], np.float64)[:, LIMB] - med[LIMB]).mean()
dev_after = np.abs(jp2[:, LIMB] - med[LIMB]).mean()
print("V2 limb amp 1.15; dev", round(float(dev_before), 3), "->", round(float(dev_after), 3))
