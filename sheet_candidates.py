import numpy as np, imageio.v2 as imageio, subprocess, os
from pathlib import Path
PY = '../ljy_Demo/supermimic/NJU-SuperMimic/.venv/bin/python'
SEGS = ['raise','qunqing_crop30','mirotic_part1','mirotic_part4','kongyunji_crop','hiphop','mirotic_part2','mirotic_part3']
os.makedirs('/tmp/seg_vids2', exist_ok=True)
os.makedirs('/tmp/seg_sheets2', exist_ok=True)
for n in SEGS:
    vp = f'/tmp/seg_vids2/{n}.mp4'
    cmd = [PY,'render_blue_motion.py','--npz',f'npz/{n}.npz','--out',vp,'--fps','5','--width','320','--height','240','--upright','--max-tilt','8','--cam-static','--azimuth','90','--distance','4.2']
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode!=0:
        print('FAIL',n,r.stderr[-300:]); continue
    vid = imageio.get_reader(vp)
    nf = vid.count_frames()
    idx = np.linspace(0, nf-1, 8).astype(int)
    fr = [vid.get_data(i) for i in idx]
    vid.close()
    from PIL import Image
    h,w = fr[0].shape[:2]
    fr = [np.asarray(Image.fromarray(f).resize((240,int(240*h/w)))) for f in fr]
    fh,fw = fr[0].shape[:2]
    rows=[]
    for r_ in range(2):
        rows.append(np.concatenate(fr[r_*4:(r_+1)*4], axis=1))
    sheet = np.concatenate(rows, axis=0)
    imageio.imwrite(f'/tmp/seg_sheets2/{n}.jpg', sheet)
    print('OK',n,nf,'frames')
print('DONE')
