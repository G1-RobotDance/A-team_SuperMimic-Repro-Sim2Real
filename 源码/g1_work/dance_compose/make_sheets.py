"""把每段低清渲染视频抽 6 帧拼成 3x2 缩略图，供逐段查看动作内容。"""
import numpy as np
import imageio.v2 as imageio
from pathlib import Path

VID = Path("/tmp/seg_vids")
OUT = Path("/tmp/seg_sheets")
OUT.mkdir(exist_ok=True)

SEGS = ["fuguang_crop","hiphop","jam_5to15","kaitian","kongyunji_crop",
        "lantingxu_crop","lunba_crop","mirotic_part1","mirotic_part2",
        "mirotic_part3","mirotic_part4","qunqing_crop30","raise","tangjiao",
        "val3","val4_qinggu","val5","val6_0to25"]

for n in SEGS:
    vp = VID / (n + ".mp4")
    if not vp.exists():
        print("MISS", n); continue
    vid = imageio.get_reader(vp)
    nf = vid.count_frames()
    idx = np.linspace(0, nf-1, 6).astype(int)
    frames = []
    for i in idx:
        f = vid.get_data(i)
        frames.append(f)
    vid.close()
    h, w = frames[0].shape[:2]
    # 统一缩到 300 宽
    import numpy as np
    def rs(f):
        import numpy as np
        from PIL import Image
        im = Image.fromarray(f).resize((300, int(300*h/w)))
        return np.asarray(im)
    frames = [rs(f) for f in frames]
    fh, fw = frames[0].shape[:2]
    pad = 4
    rows = []
    for r in range(2):
        row = np.concatenate(frames[r*3:(r+1)*3], axis=1)
        rows.append(row)
    sheet = np.concatenate(rows, axis=0)
    imageio.imwrite(OUT / (n + ".jpg"), sheet)
    print("sheet", n, sheet.shape)
print("SHEETS_DONE")
