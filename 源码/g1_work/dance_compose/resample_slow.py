import numpy as np, sys
from pathlib import Path
D = Path('./dance_compose')
SRC = D / 'dance_choreo_v3.npz'
OUT = D / 'dance_choreo_v3_slow50.npz'
SLOW = 0.5
KEYS = ['joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w']
VEL_KEYS = {'joint_vel','body_lin_vel_w','body_ang_vel_w'}
z = np.load(SRC, allow_pickle=True)
T = len(z['joint_pos'])
T2 = int(round(T / SLOW))
u = np.arange(T2) * SLOW
u0 = np.floor(u).astype(int)
u1 = np.minimum(u0 + 1, T - 1)
w = (u - u0)[:, None]
def lerp(arr, is_vel=False):
    a = arr[u0]; b = arr[u1]
    ww = w.reshape((T2,) + (1,) * (arr.ndim - 1))
    out = a * (1 - ww) + b * ww
    return out * SLOW if is_vel else out
out = {}
for k in KEYS:
    arr = z[k].astype(np.float64)
    if k == 'body_quat_w':
        qa = arr[u0]; qb = arr[u1]
        dot = np.sum(qa * qb, axis=-1, keepdims=True)
        qb = np.where(dot < 0, -qb, qb)
        ww = w[:, :, None]
        q = qa * (1 - ww) + qb * ww
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        out[k] = q
    else:
        out[k] = lerp(arr, is_vel=(k in VEL_KEYS))
for k in ['fps','input_fps','joint_names','body_names','source']:
    if k in z.files:
        out[k] = z[k]
np.savez(OUT, **out)
print(f'resample {T} -> {T2} frames, {T/50:.1f}s -> {T2/50:.1f}s (x{SLOW} speed)')
chk = np.load(OUT, allow_pickle=True)
print('z range', round(float(chk["body_pos_w"][:,0,2].min()),2), round(float(chk["body_pos_w"][:,0,2].max()),2))
print('saved', OUT)
