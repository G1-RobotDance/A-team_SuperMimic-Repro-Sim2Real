"""拼一支优雅版舞蹈：只用跳舞视频里裁剪出的中国舞动作片段，源头避开倾斜坏帧。"""
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
import sys
sys.path.insert(0, './dance_compose')
from compose_dance import align_rigid, blend_segments, concat, quat_mul, quat_conj

NPZ_DIR = Path('./dance_compose/npz')
OUT = NPZ_DIR / 'elegant_dance.npz'
KEYS = ['joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w']
CLIP_LEN = 150       # 5s @50fps
BLEND = 20
MAX_TILT = 20        # 源头筛选：root倾斜超过此角度的帧视为坏帧

def root_tilt(q_wxyz):
    qx = np.stack([q_wxyz[:,1],q_wxyz[:,2],q_wxyz[:,3],q_wxyz[:,0]],-1)
    e = Rotation.from_quat(qx).as_euler('xyz',degrees=True)
    return np.abs(e[:,0])+np.abs(e[:,1])

def pick_clean(data, length, tilt_limit=MAX_TILT):
    jp=data['joint_pos']; rp=data['body_pos_w'][:,0,:]; rq=data['body_quat_w'][:,0,:]
    tilt=root_tilt(rq); dj=np.abs(np.diff(jp,axis=0)).max(axis=1)
    bad=(tilt>tilt_limit)|(rp[:,2]<0.62)|(rp[:,2]>0.95)|(np.abs(jp).max(axis=1)>3.0)
    bad_dj=np.concatenate([[False],dj>0.60])
    bad=bad|bad_dj
    cs=np.concatenate([[0],np.cumsum(bad.astype(int))])
    T=len(jp); best=None
    for s in range(0,T-length,5):
        e=s+length
        if cs[e]-cs[s]>0: continue
        score=1.0/(1.0+np.mean(tilt[s:e])/10)  # 偏好平均倾斜小的段
        if best is None or score>best[0]: best=(score,s)
    return best[1] if best else None

def main():
    names=sys.argv[1:] if len(sys.argv)>1 else ['lantingxu_crop','fuguang_crop']
    cands={}
    for n in names:
        p=NPZ_DIR/(n+'.npz')
        if not p.exists(): print('SKIP',n); continue
        z=np.load(p); cands[n]={k:z[k] for k in KEYS}
    selected=[]
    for n,data in cands.items():
        s=pick_clean(data,CLIP_LEN)
        if s is None: print('NO CLEAN WINDOW',n); continue
        seg={k:data[k][s:s+CLIP_LEN].astype(np.float32).copy() for k in KEYS}
        print('picked %-18s start%4d tilt%.1f z[%.2f,%.2f]'%(n,s,root_tilt(seg['body_quat_w'][:,0,:]).mean(),seg['body_pos_w'][:,0,2].min(),seg['body_pos_w'][:,0,2].max()))
        selected.append(seg)
    if not selected: print('NO SEGMENTS'); return
    parts=[selected[0]]
    for i in range(1,len(selected)):
        prev=parts[-1]; seg=selected[i]
        align_rigid(seg, prev['body_pos_w'][-1,0].copy(), prev['body_quat_w'][-1,0].copy())
        trans=blend_segments(prev,seg,BLEND)
        parts[-1]={k:v[:-BLEND] for k,v in prev.items()}
        parts.append(trans)
        parts.append({k:v[BLEND:] for k,v in seg.items()})
    final=concat(parts)
    meta={'fps':np.array([50.0],np.float32),'input_fps':np.array([30.0],np.float32),
          'joint_names':np.array(['j%d'%i for i in range(29)]),'body_names':np.array(['b%d'%i for i in range(30)]),
          'source':np.array('elegant chinese dance')}
    np.savez(OUT,**meta,**final)
    T=len(final['joint_pos']); dj=np.abs(np.diff(final['joint_pos'],axis=0)).max(axis=1)
    print('SAVED',OUT,'frames',T,'=%.1fs'%(T/50),'maxdj %.3f'%dj.max(),'tiltmax %.0f'%root_tilt(final['body_quat_w'][:,0,:]).max())

if __name__=='__main__': main()
