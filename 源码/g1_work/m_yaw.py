import sys, numpy as np
sys.path.insert(0, "../ljy_Demo/supermimic/NJU-SuperMimic/scripts")
import render_video as rv
from pathlib import Path
def yaw(q):
    w,x,y,z = q[:,0],q[:,1],q[:,2],q[:,3]
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
CK=Path("./logs/g1_choreo_ft/ckpt_0300000.pt")
for tag, dd, ns in [("旧 fix_slow85","val_new_fix_slow85",2294), ("新 fix2_slow85","val_new_fix2_slow85",2294)]:
    c = rv.rollout(CK, [f"./data/npz/{dd}/new_dance.npz"], ns, "cuda:0")[0]
    ry = np.degrees(np.unwrap(yaw(c["robot_q"][:,3:7])))
    gy = np.degrees(np.unwrap(yaw(c["ref_q"][:,3:7])))
    def rep(name, y):
        r = np.diff(y)*25.0
        jerk = np.abs(np.diff(r))*25.0
        print(f"   {name:8s} 峰值{np.abs(r).max():6.0f} deg/s | 均值{np.abs(r).mean():5.1f} | 角加速度峰值{jerk.max():7.0f} deg/s^2 | >150deg/s帧{(np.abs(r)>150).sum():3d}")
    print("==",tag)
    rep("参考", gy); rep("机器人", ry)
