import os
os.environ.setdefault('MUJOCO_GL','egl')
import sys, numpy as np, mujoco, imageio.v2 as imageio
sys.path.insert(0,'../ljy_Demo/supermimic/NJU-SuperMimic/scripts')
from render_video import build_scene
from scipy.spatial.transform import Rotation
z=np.load('./dance_compose/npz/dance_all_clean.npz')
rp=z['body_pos_w'][0,0,:].astype(float); jp=z['joint_pos'][0].astype(float)
BLUE=(0.30,0.55,1.00,1.0)
model=build_scene(480,480)
for i in range(model.ngeom):
    if model.geom_bodyid[i]>0:
        model.geom_rgba[i]=BLUE; model.geom_matid[i]=-1
r=mujoco.Renderer(model,height=480,width=480)
d=mujoco.MjData(model)
cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE
cam.azimuth=150; cam.elevation=-15; cam.distance=3.0
cam.lookat[:]=[0,0,0.85]
imgs=[]
for yd in [0,90,180,270]:
    q=Rotation.from_euler('z',np.radians(yd)).as_quat()  # xyzw
    qw=np.array([q[3],q[0],q[1],q[2]])
    d.qpos[:]=np.concatenate([np.array([0,0,0.85]),qw,jp])
    mujoco.mj_kinematics(model,d)
    r.update_scene(d,camera=cam)
    imgs.append(r.render())
s=np.concatenate([np.concatenate(imgs[:2],1),np.concatenate(imgs[2:],1)],0)
imageio.imwrite('./dance_compose/solo/facing_test.jpg',s)
print('saved; order TL=yaw0 TR=yaw90 BL=yaw180 BR=yaw270, camera azimuth=150')
