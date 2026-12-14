import sys, subprocess, glob, os, numpy as np
from PIL import Image
pdf=sys.argv[1]; thr=float(sys.argv[2]) if len(sys.argv)>2 else 0.06
import tempfile; d=tempfile.mkdtemp(prefix="gapimg_"); subprocess.run(f"rm -rf {d}; mkdir -p {d}; pdftoppm -r 50 -gray -png {pdf} {d}/p",shell=True)
fs=sorted(glob.glob(d+"/p*.png")); n=len(fs)
for k,f in enumerate(fs,1):
    a=np.array(Image.open(f).convert("L"))<200; H,W=a.shape
    top,bot=int(0.07*H),int(0.94*H)
    for name,(x0,x1) in {"L":(int(0.07*W),int(0.49*W)),"R":(int(0.51*W),int(0.93*W))}.items():
        rows=a[top:bot,x0:x1].any(axis=1)
        # longest blank run
        best=cur=0;start=bs=0
        for i,r in enumerate(rows):
            if not r:
                if cur==0: start=i
                cur+=1
                if cur>best: best,bs=cur,start
            else: cur=0
        frac=best/(bot-top)
        if frac>thr and not (k==n): print(f"page {k} col {name}: blank {frac:.0%} at y={bs/(bot-top):.0%}")
print("pages",n)
