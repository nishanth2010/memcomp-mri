import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nf_common.py")).read())
import numpy as np
res=["LUT","FF","BRAM","URAM","DSP"]
kv=[93.45,10.03,44.44,100.0,56.97]; zc=[95.48,9.21,61.54,0.0,81.89]
fig,(ax,ax2)=plt.subplots(1,2,figsize=(W2,2.2),gridspec_kw=dict(width_ratios=[1.25,1]))
fig.subplots_adjust(left=0.07,right=0.99,bottom=0.2,top=0.86,wspace=0.32)
x=np.arange(len(res)); w=0.36
b1=ax.bar(x-w/2,kv,w,color=OI["blue"],label="KV260 (XCK26), $P$ = 32")
b2=ax.bar(x+w/2,zc,w,color=OI["verm"],label="ZCU104 (XCZU7EV), $P$ = 64")
for bars,vals in [(b1,kv),(b2,zc)]:
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+2,f"{v:.1f}" if v>0 else "0",ha="center",fontsize=5.5)
ax.set_xticks(x); ax.set_xticklabels(res); ax.set_ylim(0,118); ax.set_ylabel("Utilisation of device (%)")
ax.legend(loc="upper center",bbox_to_anchor=(0.5,1.2),ncol=2,fontsize=5.8)
ax.text(-0.1,1.12,"(a)",transform=ax.transAxes,fontsize=8,weight="bold")
# (b) LUT breakdown
parts=["DMM core","MLP core","SmartConnect + reset"]
kvl=[106020,2921,515]; zcl=[216556,2919,524]
cols=[OI["purple"],OI["green"],OI["grey"]]
for i,(lab,vals,tot) in enumerate([("KV260",kvl,117120),("ZCU104",zcl,230400)]):
    left=0
    for j,v in enumerate(vals):
        ax2.barh(i,v/1000,left=left,color=cols[j],height=0.5,label=parts[j] if i==0 else None); left+=v/1000
    ax2.barh(i,tot/1000,color="none",ec="#555",height=0.5,ls=(0,(3,2)),lw=0.7)
    ax2.text(tot/1000+3,i,f"{vals[0]:,} + {vals[1]:,} + {vals[2]}\nof {tot:,} LUTs",va="center",fontsize=5.3)
ax2.set_yticks([0,1]); ax2.set_yticklabels(["KV260","ZCU104"]); ax2.set_xlim(0,330); ax2.set_xlabel("LUTs (thousands); dashed: device total")
ax2.invert_yaxis(); ax2.legend(loc="upper center",bbox_to_anchor=(0.45,1.2),ncol=3,fontsize=5.6,handlelength=1.2,columnspacing=0.8)
ax2.text(-0.16,1.12,"(b)",transform=ax2.transAxes,fontsize=8,weight="bold")
save(fig,"FigS_utilisation")
