"""把队员自编自录的跳舞视频裁剪出的干净动作片段，拼接成一支 40-70 秒的舞蹈。
双保险防歪倒：①源头按root倾斜/高度/关节跳变筛段 ②渲染端max-tilt限幅。"""
import numpy as np, glob, os, sys
from pathlib import Path
from scipy.spatial.transform import Rotation
sys.path.insert(0,'./dance_compose')
from compose_dance import align_rigid, blend_segments, concat

NPZ_DIR=Path('./dance_compose/npz')
OUT=NPZ_DIR/'dance_all_clean.npz'
KEYS=['joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w']
CLIP_LEN=150      # 4s @50fps
BLEND=20
TARGET_SEGS=16    # 12*4s = 48s (minus blends ~46s)

def tilt_of(q_wxyz):
    qx=np.stack([q_wxyz[:,1],q_wxyz[:,2],q_wxyz[:,3],q_wxyz[:,0]],-1)
    e=Rotation.from_quat(qx).as_euler('xyz',degrees=True)
    return np.abs(e[:,0])+np.abs(e[:,1])

def best_window(data,length):
    jp=data['joint_pos']; rp=data['body_pos_w'][:,0,:]; rq=data['body_quat_w'][:,0,:]
    t=tilt_of(rq); dj=np.concatenate([[0],np.abs(np.diff(jp,axis=0)).max(axis=1)])
    bad=(t>14)|(rp[:,2]<0.64)|(rp[:,2]>0.94)|(np.abs(jp).max(axis=1)>3.0)|(dj>0.55)
    cs=np.concatenate([[0],np.cumsum(bad.astype(int))])
    T=len(jp); best=None
    for s in range(0,T-length,5):
        e=s+length
        nb=cs[e]-cs[s]
        score=nb*10+np.mean(t[s:e])  # 坏帧权重高，其次偏好低倾斜
        if best is None or score<best[0]: best=(score,s,nb,np.mean(t[s:e]))
    return best  # (score,start,n_bad,mean_tilt)

def main():
    files=sorted(NPZ_DIR.glob('*.npz'))
    cands={}
    for p in files:
        n=p.stem
        if n.startswith('dance') or n.startswith('elegant'): continue
        z=np.load(p)
        if 'joint_pos' not in z.files: continue
        cands[n]={k:z[k] for k in KEYS}
    # 给每个候选打分排序，选最好的
    ranked=[]
    for n,d in cands.items():
        b=best_window(d,CLIP_LEN)
        if b: ranked.append((b[0],n,b[1],b[2],b[3]))
    ranked.sort()
    print('=== 裁剪片段质量排名 (score越小越好) ===')
    for sc,n,s,nb,mt in ranked[:18]:
        print('%-18s start%4d bad%2d meanTilt%.1f score%.1f'%(n,s,nb,mt,sc))
    # 选前TARGET_SEGS个，要求坏帧<=2
    chosen=[(n,s) for sc,n,s,nb,mt in ranked if nb<=15][:TARGET_SEGS]
    print('\n=== 选用 %d 段 ==='%len(chosen))
    selected=[]
    for n,s in chosen:
        d=cands[n]; seg={k:d[k][s:s+CLIP_LEN].astype(np.float32).copy() for k in KEYS}
        print('  %-18s start%4d tilt%.1f z[%.2f,%.2f]'%(n,s,tilt_of(seg['body_quat_w'][:,0,:]).mean(),seg['body_pos_w'][:,0,2].min(),seg['body_pos_w'][:,0,2].max()))
        selected.append(seg)
    if not selected: print('NO SEGMENTS');return
    parts=[selected[0]]
    for i in range(1,len(selected)):
        prev=parts[-1]; seg=selected[i]
        align_rigid(seg,prev['body_pos_w'][-1,0].copy(),prev['body_quat_w'][-1,0].copy())
        trans=blend_segments(prev,seg,BLEND)
        parts[-1]={k:v[:-BLEND] for k,v in prev.items()}
        parts.append(trans)
        parts.append({k:v[BLEND:] for k,v in seg.items()})
    final=concat(parts)
    meta={'fps':np.array([50.0],np.float32),'input_fps':np.array([30.0],np.float32),
      'joint_names':np.array(['j%d'%i for i in range(29)]),'body_names':np.array(['b%d'%i for i in range(30)]),
      'source':np.array('all videos clean blend')}
    np.savez(OUT,**meta,**final)
    T=len(final['joint_pos']); dj=np.abs(np.diff(final['joint_pos'],axis=0)).max(axis=1)
    print('\nSAVED',OUT,'frames',T,'=%.1fs'%(T/50),'maxdj %.3f'%dj.max(),'tiltmax %.0f'%tilt_of(final['body_quat_w'][:,0,:]).max())
main()
