import sys, numpy as np
src=sys.argv[1]
code=open(src).read()
import matplotlib; matplotlib.use("Agg")
from matplotlib.transforms import Bbox
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
issues=[]
def check(fig,name):
    fig.canvas.draw(); r=fig.canvas.get_renderer()
    texts=[]
    for ax in fig.axes:
        for t in ax.texts+[ax.title,ax.xaxis.label,ax.yaxis.label]+ax.get_xticklabels()+ax.get_yticklabels():
            if t.get_text().strip() and t.get_visible(): texts.append((ax,t,t.get_window_extent(r).expanded(1.0,1.0)))
    for t in fig.texts: 
        if t.get_text().strip(): texts.append((None,t,t.get_window_extent(r)))
    # text-text
    for i in range(len(texts)):
        for j in range(i+1,len(texts)):
            a,b=texts[i][2],texts[j][2]
            if a.overlaps(b):
                ov=Bbox.intersection(a,b)
                if ov is not None and ov.width>1.5 and ov.height>1.5:
                    issues.append(("TT",texts[i][1].get_text()[:35],texts[j][1].get_text()[:35]))
    # text vs patch border and lines
    for ax,t,bb in texts:
        if ax is None: continue
        bbs=bb.shrunk(0.94,0.8)
        for p in ax.patches:
            if isinstance(p,FancyArrowPatch):
                path=p.get_path(); v=path.vertices
                if path.codes is not None: v=v[(path.codes!=0)&(path.codes!=79)]
                v=p.get_transform().transform(v)
                for k in range(len(v)-1):
                    seg=np.linspace(v[k],v[k+1],20)
                    if any(bbs.contains(x,y) for x,y in seg):
                        issues.append(("TA",t.get_text()[:40],"arrow")); break
                continue
            ext=p.get_window_extent(r)
            if not ext.overlaps(bbs): continue
            # partially inside?
            inside=ext.x0<=bbs.x0 and ext.x1>=bbs.x1 and ext.y0<=bbs.y0 and ext.y1>=bbs.y1
            contains=bbs.x0<=ext.x0 and bbs.x1>=ext.x1 and bbs.y0<=ext.y0 and bbs.y1>=ext.y1
            if not inside and not contains and ext.width>4 and ext.height>4:
                issues.append(("TP",t.get_text()[:40],type(p).__name__+str([int(ext.x0),int(ext.y0),int(ext.x1),int(ext.y1)])))
        for l in ax.lines:
            xy=l.get_xydata(); 
            if len(xy)<2: continue
            pts=ax.transData.transform(xy)
            hit=False
            for k in range(len(pts)-1):
                seg=np.linspace(pts[k],pts[k+1],30)
                if any(bbs.contains(x,y) for x,y in seg): hit=True;break
            if hit and ax.name=="rectilinear" and not ax.axison: issues.append(("TL",t.get_text()[:40],"line"))
    for i in issues: print(name,*i)
    print(name,"issues:",len(issues))
code=code.replace('save(fig,','check(fig,')
exec(code)
