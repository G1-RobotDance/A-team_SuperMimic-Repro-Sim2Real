import numpy as np, glob, os
dirs = ['data/npz/g1_dance_drift','data/npz/val_new','data/npz/val_new2','data/npz/val_new3','data/npz/val_new4','data/npz/val_new5','data/npz/val_new6f','data/npz/val_new6vo','./data_npz/lafan1']
for d in dirs:
    for p in sorted(glob.glob(d+'/*.npz')):
        try:
            z=np.load(p)
            if 'joint_pos' not in z.files: continue
            jp=z['joint_pos']; bp=z['body_pos_w']; t=len(jp)
            root=bp[:,0,:]
            print('%-42s %4dfr %5.1fs  root[0]=(%5.2f,%5.2f,%5.2f) root[-1]=(%5.2f,%5.2f,%5.2f) jp0[%5.2f,%5.2f] jpE[%5.2f,%5.2f]'%(
                os.path.basename(p), t, t/50, *root[0], *root[-1], jp[0,0],jp[0,1],jp[-1,0],jp[-1,1]))
        except Exception as e:
            print('ERR',p,e)
