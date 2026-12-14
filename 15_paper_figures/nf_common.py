import os
RES = os.environ.get("MEMCOMP_RESULTS", ".")      # folder holding characterisation/ and external/ (repo root after the runs)
OUT = os.environ.get("FIG_OUT", "figures_out")
os.makedirs(OUT, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams.update({"font.family":"Liberation Sans","font.size":7,"axes.titlesize":7.5,"axes.labelsize":7,
 "xtick.labelsize":6.5,"ytick.labelsize":6.5,"legend.fontsize":6.3,"pdf.fonttype":42,"ps.fonttype":42,
 "axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"xtick.major.size":2.5,"ytick.major.size":2.5,
 "axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"savefig.dpi":600,"lines.linewidth":1.1})
# Okabe-Ito
OI=dict(blue="#0072B2",orange="#E69F00",green="#009E73",verm="#D55E00",sky="#56B4E9",purple="#CC79A7",yellow="#F0E442",grey="#7f7f7f",black="#000000")
LIGHT=dict(blue="#DCEBF5",orange="#FBEFD6",green="#D6F0E8",verm="#F8E1D3",grey="#EFEFEF",purple="#F5E3EE")
W2=7.16; W1=3.5
def box(ax,x,y,w,h,t,fc="#EFEFEF",ec="#555",fs=6.5,bold=False,lw=0.7,ha="center",r=0.6,color="black",ls="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw,ls=ls))
    if t: ax.text(x+(w/2 if ha=="center" else 0.8),y+h/2,t,ha=ha,va="center",fontsize=fs,weight="bold" if bold else "normal",color=color,linespacing=1.15)
def arr(ax,p,q,c="#333",lw=0.8,ls="-",rad=0.0,ms=7):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=ms,color=c,lw=lw,ls=ls,connectionstyle=f"arc3,rad={rad}",shrinkA=0,shrinkB=0))
def tag(ax,s,x=-0.01,y=1.0,data=False):
    if data: ax.text(x,y,s,fontsize=8,weight="bold",va="top",ha="left")
    else: ax.text(x,y,s,transform=ax.transAxes,fontsize=8,weight="bold",va="bottom",ha="right")
def save(fig,name):
    fig.savefig(f"{OUT}/{name}.pdf",bbox_inches="tight",pad_inches=0.02)
    fig.savefig(f"{OUT}/{name}.png",bbox_inches="tight",pad_inches=0.02,dpi=600)
