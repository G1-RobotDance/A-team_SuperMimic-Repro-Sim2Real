"""按主题分组，把跳舞视频裁剪出的干净动作片段拼接成约 40 秒。渲染时统一正面锁定+原地。"""
import numpy as np, sys
from pathlib import Path
from scipy.spatial.transform import Rotation
sys.path.insert(0,'./dance_compose')
from compose_dance import align_rigid, blend_segments, concat

NPZ_DIR=Path('./dance_compose/npz')
KEYS=['joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w']
CLIP_LEN=150   # 3s @50fps
BLEND=20

THEMES={
 'guofeng':['lantingxu_crop','fuguang_crop','lunba_crop','val4_qinggu','kaitian','tangjiao','val3','val6_fixed'],
 'street': ['hiphop','jam_5to15','jam_5to15_v2','mirotic_part1','mirotic_part2','mirotic_part3','mirotic_part4','qunqing_crop30','raise','val5'],
}

def tilt_of(qw):
    qx=np.stack([qw[:,1],qw[:,2],qw[:,3],qw[:,0]],-1)
    e=Rotation.from_quat(qx).as_euler('xyz',degrees=True)
    return np.abs(e[:,0])+np.abs(e[:,1])

def best_window(data,length):
    jp=data['joint_pos']; rp=data['body_pos_w'][:,0,:]; rq=data['body_quat_w'][:,0,:]
    t=tilt_of(rq); dj=np.concatenate([[0],np.abs(np.diff(jp,axis=0)).max(axis=1)])
    bad=(t>16)|(rp[:,2]<0.63)|(rp[:,2]>0.95)|(np.abs(jp).max(axis=1)>3.0)|(dj>0.58)
    cs=np.concatenate([[0],np.cumsum(bad.astype(int))])
    T=len(jp); best=None
    for s in range(0,T-length,5):
        e=s+length; nb=cs[e]-cs[s]
        score=nb*10+np.mean(t[s:e])
        if best is None or score<best[0]: best=(score,s,nb,np.mean(t[s:e]))
    return best

def build(theme, names):
    cands={}
    for n in names:
        p=NPZ_DIR/(n+'.npz')
        if not p.exists(): print('  SKIP',n); continue
        z=np.load(p)
        if 'joint_pos' not in z.files: continue
        cands[n]={k:z[k] for k in KEYS}
    ranked=[]
    for n,d in cands.items():
        b=best_window(d,CLIP_LEN)
        if b: ranked.append((b[0],n,b[1],b[2],b[3]))
    ranked.sort()
    print('  === %s 裁剪片段排名 ==='%theme)
    for sc,n,s,nb,mt in ranked:
        print('    %-18s start%4d bad%2d meanTilt%.1f'%(n,s,nb,mt))
    chosen=[(n,s) for sc,n,s,nb,mt in ranked if nb<=25][:14]
    if len(chosen)<10:
        chosen=[(n,s) for sc,n,s,nb,mt in ranked][:14]
    print('  === 选用 %d 段 ==='%len(chosen))
    selected=[]
    for n,s in chosen:
        d=cands[n]; seg={k:d[k][s:s+CLIP_LEN].astype(np.float32).copy() for k in KEYS}
        # 源头把每段root倾斜也压一下(保留yaw)，减轻渲染负担
        q=seg['body_quat_w'][:,0,:]
        qx=np.stack([q[:,1],q[:,2],q[:,3],q[:,0]],-1)
        eul=Rotation.from_quat(qx).as_euler('xyz')
        lim=np.radians(14); eul[:,0]=np.clip(eul[:,0],-lim,lim); eul[:,1]=np.clip(eul[:,1],-lim,lim)
        qn=Rotation.from_euler('xyz',eul).as_quat()
        seg['body_quat_w']=np.stack([qn[:,3],qn[:,0],qn[:,1],qn[:,2]],-1)[:,None,:].repeat(30,1)
        seg['body_quat_w'][:,0,:]=np.stack([qn[:,3],qn[:,0],qn[:,1],qn[:,2]],-1)
        selected.append((n,seg))
    parts=[selected[0][1]]
    for i in range(1,len(selected)):
        prev=parts[-1]; seg=selected[i][1]
        align_rigid(seg,prev['body_pos_w'][-1,0].copy(),prev['body_quat_w'][-1,0].copy())
        trans=blend_segments(prev,seg,BLEND)
        parts[-1]={k:v[:-BLEND] for k,v in prev.items()}
        parts.append(trans)
        parts.append({k:v[BLEND:] for k,v in seg.items()})
    final=concat(parts)
    meta={'fps':np.array([50.0],np.float32),'input_fps':np.array([30.0],np.float32),
      'joint_names':np.array(['j%d'%i for i in range(29)]),'body_names':np.array(['b%d'%i for i in range(30)]),
      'source':np.array(theme)}
    out=NPZ_DIR/('dance_'+theme+'.npz')
    np.savez(out,**meta,**final)
    T=len(final['joint_pos']); dj=np.abs(np.diff(final['joint_pos'],axis=0)).max(axis=1)
    print('  SAVED %s frames=%d =%.1fs maxdj=%.3f'%(out.name,T,T/50,dj.max()))

for theme,names in THEMES.items():
    print('===== THEME',theme,'=====')
    build(theme,names)
