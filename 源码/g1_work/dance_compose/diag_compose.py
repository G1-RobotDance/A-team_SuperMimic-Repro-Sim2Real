"""诊断拼接舞蹈参考数据的问题点。"""
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

z = np.load("./dance_compose/dance40.npz")
root = z["body_pos_w"][:, 0, :]
q = z["body_quat_w"][:, 0, :]
jp = z["joint_pos"]
T = len(jp)
print("总帧", T)

# 1. root 高度异常
zmin = root[:, 2].min()
print("root z 最低 %.3f 在帧 %d (t=%.1fs)" % (zmin, root[:, 2].argmin(), root[:, 2].argmin()/50))
for thr in [0.3, 0.4, 0.5, 0.6]:
    idx = np.where(root[:, 2] < thr)[0]
    print("  z<%.1f: %d 帧, 帧范围 %s" % (thr, len(idx), (idx[0], idx[-1]) if len(idx) else None))

# 2. 每个接缝的旋转角
# 接缝中心帧：段 i 结束于 i*267 - i*20 + (i-1)*... 计算：每段净贡献 267-20=247（最后一段267）
# 段起点: 0, 247, 494, 741, 988, 1235, 1482, 1729
bounds = [0, 247, 494, 741, 988, 1235, 1482, 1729, 1996]
for i in range(1, 8):
    c = bounds[i]-10  # 过渡段中点附近
    # 过渡段是 [bounds[i]-20, bounds[i])
    s, e = bounds[i]-20, bounds[i]
    # 过渡前后的朝向差
    qa, qb = q[s-1], q[e]
    ra = Rotation.from_quat([qa[1],qa[2],qa[3],qa[0]])
    rb = Rotation.from_quat([qb[1],qb[2],qb[3],qb[0]])
    ang = (rb*ra.inv()).magnitude()
    dpos = np.linalg.norm(root[e]-root[s-1])
    print("seam%d 帧[%d,%d): 旋转变化 %.1f度, 位置变化 %.2fm" % (i,s,e,np.degrees(ang),dpos))

# 3. 逐帧关节角跳变，列出 top 20
dj = np.abs(np.diff(jp, axis=0)).max(axis=1)
print("\n关节角跳变 top20:")
for f in np.argsort(dj)[-20:][::-1]:
    seg = max([i for i,b in enumerate(bounds) if b<=f])
    print("  帧%4d t%5.1fs 跳变%.3frad 属于段%d" % (f,f/50,dj[f],seg+1))

# 4. 摔倒附近 (帧 780-800) 的逐帧数据
print("\n摔倒附近帧 780-800 详情:")
for f in range(775, 805):
    print("  f%4d z%.2f xy(%.2f,%.2f) djmp%.3f dpos%.3f" % (
        f, root[f,2], root[f,0], root[f,1], dj[f], np.linalg.norm(root[f]-root[f-1])))

# 5. 每段中部的平均高度和关节角速度
print("\n每段统计:")
for i in range(8):
    s,e = bounds[i], bounds[i+1]
    print("  段%d t%4.1f-%4.1f z[%.2f,%.2f] mean|dj|%.3f max|dj|%.3f" % (
        i+1,s/50,e/50,root[s:e,2].min(),root[s:e,2].max(),
        np.mean(dj[s:e]), dj[s:e].max()))
