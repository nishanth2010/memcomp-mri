import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nf_common.py")).read())
import numpy as np
from matplotlib.patches import Circle, Ellipse, Polygon, Wedge, Rectangle, FancyBboxPatch, PathPatch
from matplotlib.path import Path
# pastel palette (reference style)
P=dict(green=("#DCEBD5","#7BA86A"),pink=("#F6D5D3","#C46E6A"),blue=("#D6E6F5","#5B8DC2"),orange=("#FBDDB3","#D9963A"),
       yellow=("#FFF6B8","#C9B53A"),teal=("#9FD9DC","#3E9AA0"),lav=("#E4DAF0","#8E74B5"),grey=("#ECECEC","#8A8A8A"),
       mint=("#DFF5EA","#5DAF85"),beige=("#F6F2E9","#9A9080"))
SER="Liberation Serif"
def grp(ax,x,y,w,h,title=None,key="beige",tcol="#B22222",fs=6.8,bottom=False):
    fc,ec=P[key]
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=2.2",fc=fc,ec="#555",lw=1.0,ls=(0,(3,2))))
    if title: ax.text(x+w/2,(y+2.6) if bottom else (y+h-2.9),title,ha="center",va="center",fontsize=fs,weight="bold",color=tcol)
def blk(ax,x,y,w,h,t,key="green",fs=6.2,bold=True,r=1.0,col="black"):
    fc,ec=P[key]
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=0.9))
    if t: ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,weight="bold" if bold else "normal",color=col,linespacing=1.38)
def op(ax,x,y,r,s):
    ax.add_patch(Circle((x,y),r,fc="white",ec="#222",lw=0.8))
    if s=="x":
        d=r*0.62; ax.plot([x-d,x+d],[y-d,y+d],color="#222",lw=0.8); ax.plot([x-d,x+d],[y+d,y-d],color="#222",lw=0.8)
    else:
        ax.plot([x-r*0.7,x+r*0.7],[y,y],color="#222",lw=0.8); ax.plot([x,x],[y-r*0.7,y+r*0.7],color="#222",lw=0.8)
def trap(ax,x,y,w,h,t,key="lav",fs=5.8,down=True):
    fc,ec=P[key]; i=w*0.18
    pts=[(x,y+h),(x+w,y+h),(x+w-i,y),(x+i,y)] if down else [(x+i,y+h),(x+w-i,y+h),(x+w,y),(x,y)]
    ax.add_patch(Polygon(pts,closed=True,fc=fc,ec=ec,lw=0.9)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,weight="bold")
def ln(ax,pts,c="#222",lw=0.8,head=True,ls="-"):
    xs,ys=zip(*pts); ax.plot(xs[:-1]+(xs[-1],),ys,color=c,lw=lw,ls=ls,solid_capstyle="round") if not head else None
    if head:
        ax.plot(xs[:-1],ys[:-1],color=c,lw=lw,ls=ls)
        ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle="-|>",mutation_scale=6,color=c,lw=lw,shrinkA=0,shrinkB=0,ls=ls))
def fat(ax,x1,x2,y,c,w=2.6):
    ax.add_patch(FancyArrowPatch((x1,y),(x2,y),arrowstyle=f"simple,head_width={w*2.2},head_length={w*1.6},tail_width={w}",
                 mutation_scale=1,fc=c,ec="none"))
def curvy(ax,p,q,c,rad=0.35,lw=2.2):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=9,color=c,lw=lw,connectionstyle=f"arc3,rad={rad}",shrinkA=0,shrinkB=0,alpha=0.85))
def cap(ax,x,y,t,fs=7.5):
    ax.text(x,y,t,ha="center",va="top",fontsize=fs,weight="bold",family=SER,linespacing=1.2)
