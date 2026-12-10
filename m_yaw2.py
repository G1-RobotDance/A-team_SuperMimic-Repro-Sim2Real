import sys, numpy as np
sys.path.insert(0, "../ljy_Demo/supermimic/NJU-SuperMimic/scripts")
import render_video as rv
from pathlib import Path
def yaw(q):
    w,x,y,z = q[:,0],q[:,1],q[:,2],q[:,3]
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
CK=Path("./logs/g1_choreo_ft/ckpt_0300000.pt")
dd, ns = sys.argv[1], int(sys.argv[2])
c = rv.rollout(CK, [f"./data/npz/{dd}/new_dance.npz"], ns, "cuda:0")[0]
ry = np.degrees(np.unwrap(yaw(c["robot_q"][:,3:7])))
gy = np.degrees(np.unwrap(yaw(c["ref_q"][:,3:7])))
FPS = 50.0
out={}
for name,y in (("ref",gy),("robot",ry)):
    r=np.diff(y)*FPS; a=np.abs(np.diff(r))*FPS
    print(f"{dd} {name:5s} 峰值{np.abs(r).max():6.0f} deg/s 均值{np.abs(r).mean():5.1f} 角加速度峰{a.max():7.0f} deg/s2")
    if name=="robot":
        idx=np.argsort(-a)[:6]
        print("   抖动最大时刻:", ", ".join(f"{i/FPS:.2f}s" for i in sorted(idx)))
    out[name+"_yaw"]=y; out[name+"_rate"]=r
np.savez(f"./yaw_{dd}.npz", **out)
