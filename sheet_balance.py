import numpy as np, os
os.environ.setdefault('MUJOCO_GL','egl')
import mujoco, imageio.v2 as imageio, sys
sys.path.insert(0,'../ljy_Demo/supermimic/NJU-SuperMimic/scripts')
from render_video import build_scene
from PIL import Image
from scipy.spatial.transform import Rotation as R

z=np.load('dance_choreo_v3_slow50.npz',allow_pickle=True)
rp=z['body_pos_w'][:,0,:].astype(np.float64); rq=z['body_quat_w'][:,0,:].astype(np.float64)
jp=z['joint_pos'].astype(np.float64)
# upright 处理（同渲染）
q_xyzw=np.stack([rq[:,1],rq[:,2],rq[:,3],rq[:,0]],-1)
yaw=R.from_quat(q_xyzw).as_euler('xyz')[:,2]
q_new=R.from_euler('z',yaw[:,None]).as_quat()
rq=np.stack([q_new[:,3],q_new[:,0],q_new[:,1],q_new[:,2]],-1)
qpos=np.concatenate([rp,rq,jp],axis=-1)

model=build_scene(320,240)
for i in range(model.ngeom):
    if model.geom_bodyid[i]>0:
        model.geom_rgba[i]=(0.30,0.55,1.00,1.00); model.geom_matid[i]=-1
renderer=mujoco.Renderer(model,height=240,width=320)
d=mujoco.MjData(model)
cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE
cam.azimuth,cam.elevation,cam.distance=90.0,-10.0,3.4

# 失衡帧 + 一个对照帧（健康帧）
frames=[795,460,1930,2650, 1000]  # 1000=20s 对照
imgs=[]
labels=[]
for t in frames:
    d.qpos[:]=qpos[t]; mujoco.mj_forward(model,d)
    # 标出 CoM 和支撑脚
    com=d.subtree_com[1].copy()
    lf=d.xpos[7].copy(); rf=d.xpos[13].copy()
    cam.lookat[:]=[com[0], com[1], 0.85]
    renderer.update_scene(d,camera=cam)
    imgs.append(renderer.render())
    labels.append(f't={t}({t/50:.1f}s) com=({com[0]:.2f},{com[1]:.2f}) feet=({lf[0]:.1f},{rf[0]:.1f})')
fr=[np.asarray(Image.fromarray(f).resize((300,225))) for f in imgs]
row=np.concatenate(fr,axis=1)
imageio.imwrite('/tmp/balance_frames.jpg',row)
print('labels:')
for l in labels: print(' ',l)
print('saved')
