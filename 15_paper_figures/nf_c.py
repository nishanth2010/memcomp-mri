import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nf_common.py")).read())
import numpy as np, pandas as pd
A=pd.read_csv(f"{RES}/characterisation/accuracy_to_solution.csv")
T=pd.read_csv(f"{RES}/characterisation/ttt.csv")
fig=plt.figure(figsize=(W2,2.85))
# (a) target-band share
ax=fig.add_axes([0.075,0.25,0.27,0.64]); tag(ax,"(a)",-0.30,1.03)
order=[("greedy","Greedy swap"),("ga","Genetic alg."),("sa","Sim. annealing"),("sb_ls","SB + local search"),
 ("dmm_noltm","DMM, no LTM"),("dmm_w4","DMM"),("dmm_noltm_int","DMM int., no LTM"),("dmm_w4_int","DMM integer"),("pso","Binary PSO"),("sb","Sim. bifurcation")]
yy=np.arange(len(order))[::-1]
for (arch,src,mk,col,lab,off) in [("resnet18","fp32","o",OI["blue"],"ResNet-18",0.17),("mobilenet_v3_small","fp32","s",OI["orange"],"MobileNetV3-S",-0.17)]:
    for i,(k,_) in enumerate(order):
        r=A[(A.arch==arch)&(A.source==src)&(A.method==k)].iloc[0]
        isd=k.startswith("dmm")
        ax.plot([r.target_lo*100,r.target_hi*100],[yy[i]+off]*2,color=col,lw=0.8)
        ax.scatter(r.target_share*100,yy[i]+off,marker=mk,s=14,color=col if not isd else "white",ec=col,lw=0.9,zorder=3,label=lab if i==0 else None)
ax.set_yticks(yy); ax.set_yticklabels([o[1] for o in order])
for t in ax.get_yticklabels():
    if t.get_text().startswith("DMM"): t.set_weight("bold")
ax.set_xlim(15,100); ax.set_xlabel("QUBOs with mask F1 ≥ tabu − 0.5 pt (%)")
ax.legend(loc="lower left",bbox_to_anchor=(-0.02,0.98),ncol=2,handletextpad=0.2,columnspacing=0.8)
# (b) TTT ECDF SK-128 1%
ax2=fig.add_axes([0.44,0.25,0.24,0.64]); tag(ax2,"(b)",-0.17,1.03)
S=T[T.family=="sk_128"]
sty={"sa":("Sim. annealing (CPU)",OI["grey"],"-"),"tabu":("Tabu (CPU)",OI["black"],"-"),"dmm":("DMM float (CPU)",OI["sky"],"-"),
     "dmm_int":("DMM integer (CPU)",OI["blue"],"-"),"dmm_hw_kv260":("DMM core KV260 (proj.)",OI["purple"],"--"),"dmm_hw_zcu104":("DMM core ZCU104 (proj.)",OI["verm"],"--")}
for k,(lab,c,ls) in sty.items():
    s=S[S.solver==k]; tt=[]
    for seed,g in s.groupby("seed"):
        ok=g[g.gap<=0.01]; tt.append(ok.seconds.min() if len(ok) else np.inf)
    tt=np.sort(np.array(tt)); n=len(tt); fin=tt[np.isfinite(tt)]
    xs=np.concatenate([[1e-3],np.repeat(fin,2),[1e3]]); ys=np.concatenate([[0],np.repeat(np.arange(len(fin)+1)/n,2)[1:]])
    xs=np.concatenate([[1e-3],*[[t,t] for t in fin],[1e3]]); ys=[0]
    for j in range(len(fin)): ys+=[j/n,(j+1)/n]
    ys+=[len(fin)/n]
    ax2.plot(xs,np.array(ys)*100,color=c,ls=ls,lw=1.0,label=lab)
ax2.set_xscale("log"); ax2.set_xlim(1e-2,3e2); ax2.set_ylim(-3,105)
ax2.set_xlabel("Wall-clock time (s, log)"); ax2.set_ylabel("SK-128 instances within 1% (%)")
h,l=ax2.get_legend_handles_labels(); fig.legend(h,l,loc="lower center",bbox_to_anchor=(0.5,0.0),ncol=6,fontsize=5.6,handlelength=1.8,columnspacing=1.0,handletextpad=0.4,title="(b) solvers:",title_fontsize=5.6)
# (c) reselection time
ax3=fig.add_axes([0.78,0.25,0.21,0.64]); tag(ax3,"(c)",-0.22,1.03)
lab=["Greedy swap\n(x86, 1 core)","Tabu\n(x86, 1 core)","DMM integer\n(x86, 10k steps)","DMM core KV260\n(10k, projected)","DMM core ZCU104\n(10k, projected)"]
val=[0.29e-3,0.166,20.4,0.327,0.156]; lo=[None,None,13.7,None,None]
cols=[OI["grey"],OI["black"],OI["blue"],OI["purple"],OI["verm"]]
y=np.arange(len(lab))[::-1]
for i in range(len(lab)):
    proj="projected" in lab[i]
    ax3.barh(y[i],val[i],color="white" if proj else cols[i],ec=cols[i],hatch="////" if proj else None,lw=0.8,height=0.62)
    txt={0:"0.29 ms",1:"166 ms",2:"13.7–20.4 s",3:"327 ms",4:"156 ms"}[i]
    if i==2: ax3.text(2e-4,y[i],txt,va="center",fontsize=5.7,color="white",weight="bold")
    else: ax3.text(val[i]*1.4,y[i],txt,va="center",fontsize=5.7)
ax3.set_xscale("log"); ax3.set_xlim(1e-4,2e3); ax3.set_yticks(y); ax3.set_yticklabels(lab,fontsize=5.6)
ax3.set_xlabel("Re-selection time, pool 64 (s, log)")
save(fig,"Fig3_dmm_characterisation")
