import sys, numpy as np, math
sys.path.insert(0, "../ljy_Demo/supermimic/NJU-SuperMimic/scripts")
import render_video as rv
from pathlib import Path
CK = Path("./logs/g1_choreo_ft/ckpt_0300000.pt")

def yaw(q):
    w,x,y,z = q[:,0],q[:,1],q[:,2],q[:,3]
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))

def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi

runs = [("cut39_wrist","val_new_wrist",1950),("cut35_wrist","val_new_cut35_wrist",1750)]
curves={}
for tag,dd,ns in runs:
    f=[f"./data/npz/{dd}/new_dance.npz"]
    c = rv.rollout(CK, f, ns, "cuda:0")[0]
    rq,gq = c["robot_q"], c["ref_q"]
    ye = np.degrees(wrap(yaw(gq[:,3:7]) - yaw(rq[:,3:7])))
    err = np.abs(rq[:,7:]-gq[:,7:]).mean(axis=1)
    curves[tag]=(ye,err)
    print("==",tag,"frames",len(ye))

print()
print(" sec | cut35 yaw  jerr | cut39 yaw  jerr")
for s in range(0,36):
    a=s*50
    row=f"{s:4d} |"
    for tag in ["cut35_wrist","cut39_wrist"]:
        ye,err=curves[tag]
        if a < len(ye):
            seg=slice(max(0,a-50),min(len(ye),a+50))
            row+=f" {ye[a]:8.1f} {err[seg].mean():5.3f} |"
        else:
            row+="     n/a   n/a |"
    print(row)

# 用同一窗口 0-35s 公平比较
print()
for tag,(ye,err) in curves.items():
    n=min(1750,len(ye))
    print(f"{tag}: [0-35s] mean|yaw|={np.abs(ye[:n]).mean():.2f} deg, mean jerr={err[:n].mean():.3f}")
