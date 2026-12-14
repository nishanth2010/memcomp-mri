import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hd_common.py")).read())
import pandas as pd
rng=np.random.default_rng(0)
def stats(d):
    p=d[d.arch=="resnet18"].pivot_table(index=["seed","outer_fold","N","draw"],columns="method",values="macro_f1")
    out={}
    for m in ["reselect_tabu","reselect_greedy","reselect_dmm64","all8_refit"]:
        for N in [5,10,20]:
            x=(p.xs(N,level="N")[m]-p.xs(N,level="N")["refit"]).dropna().values*100
            bs=[rng.choice(x,len(x)).mean() for _ in range(4000)]
            out[(m,N)]=(x.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5))
    base={N:p.xs(N,level="N")["refit"].mean() for N in [5,10,20]}
    return out,base
fig=plt.figure(figsize=(W2,3.55))
a=fig.add_axes([0,0.53,1,0.47]); a.set_xlim(0,200); a.set_ylim(0,50); a.axis("off")
a.text(1,49.5,"(a)",fontsize=8,weight="bold",va="top")
# hospital icon
hx=13
a.add_patch(Rectangle((hx-9,14),18,18,fc="#F3F6FA",ec="#6B7A8C",lw=0.9))
a.add_patch(Polygon([(hx-11,32),(hx+11,32),(hx,39)],fc="#C9D6E5",ec="#6B7A8C",lw=0.9))
a.add_patch(Rectangle((hx-1.2,33),2.4,5,fc="#D62828",ec="none")); a.add_patch(Rectangle((hx-2.5,34.3),5,2.4,fc="#D62828",ec="none"))
for i in range(3):
    for j in range(2): a.add_patch(Rectangle((hx-7+i*5,23+j*4.5),3,2.8,fc="#9CC3E6",ec="#6B7A8C",lw=0.4))
a.add_patch(Rectangle((hx-2,14),4,6,fc="#8A6B4E",ec="none"))
cap(a,hx,11.5,"New site\n(public set)",fs=6.8)
fat(a,25,33,24,"#3AA6E0",w=2.0)
grp(a,35,4,46,43,"Figshare duplicate screen",key="beige",tcol="#B22222",fs=6.5)
blk(a,38,29,40,9,"head crop 128 px; retrieval by\nthumbnail + CNN embedding (+mirror)",key="yellow",fs=5.4)
blk(a,38,17,40,9,"remove SSIM ≥ 0.40\n(or $r$ ≥ 0.97 and SSIM ≥ 0.25)",key="pink",fs=5.4)
blk(a,38,6.5,40,7.5,"drop augmented copies",key="grey",fs=5.4)
ln(a,[(58,29),(58,26)]); ln(a,[(58,17),(58,14)])
fat(a,82,89,24,"#222222",w=2.0)
grp(a,91,4,47,43,"Few-shot calibration",key="mint",tcol="#1E7B34",fs=6.5)
blk(a,94,29,41,9,"$N$ = 5 / 10 / 20 pseudo-patients\nper class (SSIM groups)",key="green",fs=5.5)
blk(a,94,17,41,9,"frozen INT8 backbone → embeddings\nre-estimate $R_{i,b}$, $D_{ij}$",key="orange",fs=5.4)
blk(a,94,6.5,41,7.5,"held-out rest of the site = test",key="grey",fs=5.4)
ln(a,[(114.5,29),(114.5,26)])
fat(a,139,146,24,"#2E8B3E",w=2.0)
grp(a,148,4,51,43,"On-device adaptation",key="lav",tcol="#5B3C8C",fs=6.5)
blk(a,151,29,45,9,"QUBO → DMM core\nnew mask, $K$ = 8, 1–3 bit",key="lav",fs=5.5)
blk(a,151,17,45,9,"re-fit integer MLP only\n(352 weights)",key="pink",fs=5.5)
trap(a,158,6.3,31,8,"macro-F1 on test",key="blue",fs=5.5,down=True)
ln(a,[(173.5,29),(173.5,26)]); ln(a,[(173.5,17),(173.5,14.3)])
a.text(100,0.6,"Kept: BDNeuro-MRI 1,182 of 5,154 tumour images; PMRAM 2,233. Baselines on the same draws: MLP-only re-fit (old mask), all-channel 8-bit re-fit.",fontsize=5.5,ha="center",style="italic",color="#333")
meth=[("reselect_tabu","Re-select, tabu",OI["green"],"o"),("reselect_greedy","Re-select, greedy",OI["sky"],"^"),("reselect_dmm64","Re-select, DMM integer",OI["purple"],"D"),("all8_refit","All 512 ch. 8-bit re-fit",OI["black"],"s")]
zs={"bdneuro":0.819,"pmram":0.731}
for k,(ds,name) in enumerate([("bdneuro","BDNeuro-MRI"),("pmram","PMRAM")]):
    d=pd.read_csv(f"{RES}/external/{ds}/e12b.csv"); st,base=stats(d)
    ax=fig.add_axes([0.075+k*0.5,0.1,0.42,0.33]); ax.text(-0.12,1.03,"(b)" if k==0 else "(c)",transform=ax.transAxes,fontsize=8,weight="bold",ha="right",va="bottom")
    ax.axhline(0,color="#888",lw=0.6)
    for j,(m,lab,c,mk) in enumerate(meth):
        xs=np.array([0,1,2])+(j-1.5)*0.13
        mu=np.array([st[(m,N)][0] for N in [5,10,20]]); lo=np.array([st[(m,N)][1] for N in [5,10,20]]); hi=np.array([st[(m,N)][2] for N in [5,10,20]])
        ax.errorbar(xs,mu,yerr=[mu-lo,hi-mu],fmt=mk+"-",color=c,ms=3.2,lw=0.8,elinewidth=0.7,capsize=1.2,mfc="white" if m=="reselect_dmm64" else c,label=lab if k==0 else None)
    ax.set_xticks([0,1,2]); ax.set_xticklabels(["5","10","20"]); ax.set_xlabel("Calibration pseudo-patients per class, $N$")
    ax.set_ylabel("ΔF1 vs MLP-only re-fit (pt)")
    ax.text(0.02,0.97,f"{name}\nzero-shot CNN F1 {zs[ds]:.3f}; MLP re-fit {base[5]:.3f}–{base[20]:.3f}",transform=ax.transAxes,fontsize=5.8,va="top")
    ax.set_ylim(-1,8.5)
fig.legend(loc="lower center",bbox_to_anchor=(0.5,0.455),ncol=4,fontsize=6)
save(fig,"Fig4_onsite_reselection")
