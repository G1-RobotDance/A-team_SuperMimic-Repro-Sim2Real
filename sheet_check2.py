import numpy as np, os
os.environ.setdefault('MUJOCO_GL','egl')
import mujoco, imageio.v2 as imageio, sys
sys.path.insert(0,'../ljy_Demo/supermimic/NJU-SuperMimic/scripts')
from render_video import build_scene
from PIL import Image
from scipy.spatial.transform import Rotation
def sheet(n, frames, out):
    z=np.load(f'npz/{n}.npz',allow_pickle=True)
    rp=z['body_pos_w'][:,0,:].astype(np.float64); rq=z['body_quat_w'][:,0,:].astype(np.float64)
    jp=z['joint_pos'].astype(np.float64)
    q_xyzw=np.stack([rq[:,1],rq[:,2],rq[:,3],rq[:,0]],-1)
    yaw=Rotation.from_quat(q_xyzw).as_euler('xyz')[:,2]
    q_new=Rotation.from_euler('z',yaw[:,None]).as_quat()
    rq=np.stack([q_new[:,3],q_new[:,0],q_new[:,1],q_new[:,2]],-1)
    qpos=np.concatenate([rp,rq,jp],axis=-1)
    model=build_scene(320,240)
    for i in range(model.ngeom):
        if model.geom_bodyid[i]>0:
            model.geom_rgba[i]=(0.30,0.55,1.00,1.00); model.geom_matid[i]=-1
    renderer=mujoco.Renderer(model,height=240,width=320)
    d=mujoco.MjData(model)
    cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 90.0,-15.0,4.2
    imgs=[]
    for t in frames:
        d.qpos[:]=qpos[t]; mujoco.mj_kinematics(model,d)
        cam.lookat[:]=[np.median(rp[frames,:2],axis=0)[0], np.median(rp[frames,:2],axis=0)[1], 0.85]
        renderer.update_scene(d,camera=cam)
        imgs.append(renderer.render())
    fr=[np.asarray(Image.fromarray(f).resize((260,195))) for f in imgs]
    rows=[]
    for r_ in range(3):
        rows.append(np.concatenate(fr[r_*4:(r_+1)*4],axis=1))
    sheet=np.concatenate(rows,axis=0)
    imageio.imwrite(out,sheet)
    print('saved',out)
sheet('lantingxu_crop', list(range(370,431,5)), '/tmp/lantingxu_bend.jpg')
sheet('raise', list(range(435,486,4)), '/tmp/raise_squat.jpg')
