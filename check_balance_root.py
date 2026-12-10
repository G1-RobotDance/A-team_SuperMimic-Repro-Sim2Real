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

def root_yaw_of(rq):
    q=np.stack([rq[:,1],rq[:,2],rq[:,3],rq[:,0]],-1)
    return np.unwrap(R.from_quat(q).as_euler('xyz')[:,2])

checks = [
    ('hiphop','跳跃@19', 19),
    ('hiphop','跳跃@411', 411),
    ('mirotic_part4','弯腰@155', 155),
    ('val3','侧踢@596', 596),
    ('mirotic_part1','高抬腿@118', 118),
    ('qunqing_crop30','下蹲@1052', 1052),
    ('raise','深蹲@460', 460),
]
print('=== 跳舞视频动作片段峰值帧：CoM 越界（原始 vs upright）===')
for name,label,fr in checks:
    z=np.load(f'./dance_compose/npz/{name}.npz', allow_pickle=True)
    rp=z['body_pos_w'][:,0,:].astype(np.float64); rq=z['body_quat_w'][:,0,:].astype(np.float64)
    jp=z['joint_pos'].astype(np.float64)
    yaw_all = root_yaw_of(rq)
    yaw = float(yaw_all[fr])
    qpos_raw = np.concatenate([rp[fr], rq[fr], jp[fr]])
    d_raw = com_violation(qpos_raw, yaw)
    # upright：yaw 单位四元数 wxyz
    qz = np.array([np.cos(yaw/2),0,0,np.sin(yaw/2)])
    rq_up = np.array([qz[3],qz[0],qz[1],qz[2]])
    qpos_up = np.concatenate([rp[fr], rq_up, jp[fr]])
    d_up = com_violation(qpos_up, yaw)
    print(f'  {name:16s} {label:12s} 帧{fr:4d}  原始={d_raw:5.3f}m  upright={d_up:5.3f}m')
    z.close()
