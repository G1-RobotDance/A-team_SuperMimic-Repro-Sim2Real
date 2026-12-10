import sys, numpy as np, json
sys.path.insert(0, "../ljy_Demo/supermimic/NJU-SuperMimic/scripts")
import render_video as rv
from pathlib import Path
CK = Path("./logs/g1_choreo_ft/ckpt_0300000.pt")
dd, ns, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
def yaw(q):
    w,x,y,z = q[:,0],q[:,1],q[:,2],q[:,3]
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi
c = rv.rollout(CK, [f"./data/npz/{dd}/new_dance.npz"], ns, "cuda:0")[0]
rq,gq = c["robot_q"], c["ref_q"]
ye = np.degrees(wrap(yaw(gq[:,3:7]) - yaw(rq[:,3:7])))
err = np.abs(rq[:,7:]-gq[:,7:]).mean(axis=1)
np.savez(out, yaw=ye, jerr=err)
print("saved", out, len(ye))
