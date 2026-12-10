import os
os.environ.setdefault('MUJOCO_GL','egl')
import sys, numpy as np, mujoco
sys.path.insert(0,'../ljy_Demo/supermimic/NJU-SuperMimic/scripts')
from render_video import build_scene
from scipy.spatial.transform import Rotation as R

model = build_scene(320,240)
data = mujoco.MjData(model)
FOOT_HL, FOOT_HW = 0.13, 0.09

def com_violation(qpos, yaw):
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    com = data.subtree_com[1][:2].copy()
    lf = data.xpos[7][:2].copy(); rf = data.xpos[13][:2].copy()
    lfz = float(data.xpos[7][2]); rfz = float(data.xpos[13][2])
    u = np.array([np.cos(yaw), np.sin(yaw)]); v = np.array([-np.sin(yaw), np.cos(yaw)])
    if abs(lfz-rfz) < 0.06:
        mid=(lf+rf)/2
        lu=float(np.dot(lf-mid,u)); ru=float(np.dot(rf-mid,u)); lv=float(np.dot(lf-mid,v)); rv=float(np.dot(rf-mid,v))
        hu=max(abs(lu),abs(ru))+FOOT_HL; hv=max(abs(lv),abs(rv))+FOOT_HW
    else:
        mid = lf if lfz<rfz else rf; hu=FOOT_HL; hv=FOOT_HW
    cu=float(np.dot(com-mid,u)); cv=float(np.dot(com-mid,v))
    return float(np.hypot(max(abs(cu)-hu,0), max(abs(cv)-hv,0)))

segs = ['kaitian','hiphop','mirotic_part4','tangjiao','qunqing_crop30','val3','mirotic_part1','val5','lunba_crop','raise']
print('=== 跳舞视频片段整段越界（完整姿态，每5帧采样）===')
for name in segs:
    p=f'./dance_compose/npz/{name}.npz'
    try: z=np.load(p, allow_pickle=True)
    except: print(f'  {name:16s} 不存在'); continue
    rp=z['body_pos_w'][:,0,:].astype(np.float64); rq=z['body_quat_w'][:,0,:].astype(np.float64)
    jp=z['joint_pos'].astype(np.float64)
    T=len(jp)
    q=np.stack([rq[:,1],rq[:,2],rq[:,3],rq[:,0]],-1)
    yaw=np.unwrap(R.from_quat(q).as_euler('xyz')[:,2])
    vs=[]
    for t in range(0,T,5):
        qpos=np.concatenate([rp[t],rq[t],jp[t]])
        vs.append(com_violation(qpos, float(yaw[t])))
    vs=np.array(vs)
    print(f'  {name:16s} 越界>0.05m={100*(vs>0.05).mean():4.1f}%  >0.10m={100*(vs>0.10).mean():4.1f}%  max={vs.max():.3f}m')
    z.close()
