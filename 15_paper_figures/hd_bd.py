import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hd_common.py")).read())
fig=plt.figure(figsize=(W2,3.0))
a=fig.add_axes([0,0,1,1]); a.set_xlim(0,200); a.set_ylim(0,84); a.axis("off")
def ip(x,y,w,h,name,sub,ports_l=(),ports_r=()):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.8",fc="#EEF3F9",ec="#6E8BAA",lw=0.9))
    a.text(x+w/2,y+h+1.6,name,ha="center",fontsize=6.2,weight="bold")
    a.text(x+w/2,y-2.4,sub,ha="center",fontsize=5.2,color="#3A5A7A",style="italic")
    for i,p in enumerate(ports_l):
        yy=y+h-3.2-i*3.4; a.plot([x-1.5,x],[yy,yy],color="#333",lw=0.8); a.text(x+0.8,yy,p,fontsize=4.9,va="center")
    for i,p in enumerate(ports_r):
        yy=y+h-3.2-i*3.4; a.plot([x+w,x+w+1.5],[yy,yy],color="#333",lw=0.8); a.text(x+w-0.8,yy,p,fontsize=4.9,va="center",ha="right")
# PS
ip(6,40,40,26,"ps","Zynq UltraScale+ PS (zynq_ultra_ps_e)",ports_r=("M_AXI_HPM0_FPD","pl_clk0","pl_resetn0","maxihpm0_aclk"))
a.add_patch(FancyBboxPatch((10,49),20,8,boxstyle="round,pad=0,rounding_size=0.8",fc="#D7E3F0",ec="#6E8BAA",lw=0.6))
a.text(20,53,"4× Cortex-A53\n(PYNQ, Python)",ha="center",va="center",fontsize=5.2)
# rst
ip(58,20,26,14,"rst","proc_sys_reset",ports_l=("ext_reset_in","slowest_sync_clk"),ports_r=("periph._aresetn",))
# sc
ip(58,44,26,20,"sc","AXI SmartConnect",ports_l=("S00_AXI","aclk","aresetn"),ports_r=("M00_AXI","M01_AXI"))
# dmm, mlp
ip(100,52,30,14,"dmm","dmm_ovl → dmm_par_axil",ports_l=("s_axi","aclk","aresetn"))
ip(100,24,30,14,"mlp","quant_mlp_axil",ports_l=("s_axi","aclk","aresetn"))
a.text(115,46.2,"@ 0xA000_0000 (64 KB)",fontsize=5.2,ha="center",color="#8B1A4A",weight="bold")
a.text(115,18.2,"@ 0xA001_0000",fontsize=5.2,ha="center",color="#8B1A4A",weight="bold")
# AXI nets (thick)
def bus(pts,c="#2F5D8C",lw=1.6): a.plot(*zip(*pts),color=c,lw=lw,solid_joinstyle="miter")
bus([(47.5,62.8),(53,62.8),(53,60.8),(56.5,60.8)])
bus([(85.5,60.8),(92,60.8),(92,62.8),(98.5,62.8)])
bus([(85.5,57.4),(93,57.4),(93,34.8),(98.5,34.8)])
# clock and reset nets
G="#2E8B3E"; R="#B22222"
def net(pts,c): a.plot(*zip(*pts),color=c,lw=0.8)
net([(47.5,59.4),(50,59.4),(50,12),(95,12),(95,59.4),(98.5,59.4)],G)
net([(47.5,52.6),(50,52.6)],G); net([(50,57.4),(56.5,57.4)],G); net([(50,27.4),(56.5,27.4)],G); net([(95,31.4),(98.5,31.4)],G)
net([(47.5,56),(52,56),(52,30.8),(56.5,30.8)],R)
net([(85.5,30.8),(90,30.8),(90,56),(98.5,56)],R); net([(90,28),(98.5,28)],R)
net([(90,30.8),(90,16),(54,16),(54,54),(56.5,54)],R)
a.text(73,8.3,"pl_clk0: 71.43 MHz (KV260) / 75 MHz (ZCU104)",fontsize=5.3,color="#1E7B34",ha="center",weight="bold")
a.text(73,3.6,"AXI4-Lite only, no DMA: clauses, embeddings and weights are written as registers",fontsize=5.0,color="#444",ha="center",style="italic")
# zoom insets
grp(a,138,46,60,36,"DMM core (inset)",key="lav",tcol="#5B3C8C",fs=6.2)
blk(a,141,63,26,10,"$P$ clause lanes\n(URAM / BRAM)",key="pink",fs=5.3)
blk(a,169,63,26,10,"$v$, $x_s$, $x_l$\nstate banks",key="blue",fs=5.3)
blk(a,141,50,54,9,"Euler update $dt=2^{-k}$  ·  energy check  ·  best $x^{*}$",key="green",fs=5.3)
ln(a,[(167,68),(169,68)]); ln(a,[(168,63),(168,59)])
grp(a,138,6,60,36,"Integer MLP core (inset)",key="mint",tcol="#1E7B34",fs=6.2)
blk(a,141,23,13,10,"$K$ = 8\ninputs\n1–3 bit",key="yellow",fs=5.2)
blk(a,157,23,20,10,"32 hidden, ReLU\nrequant. to\nuint8 (S = 16)",key="orange",fs=5.2)
blk(a,180,23,15,10,"3 classes\n8-bit weights\n24-bit acc.",key="pink",fs=5.2)
blk(a,141,9.5,54,8,"7 DSP, 2,921 LUT (KV260)",key="grey",fs=5.3)
ln(a,[(154,28),(157,28)]); ln(a,[(177,28),(180,28)])
a.plot([130.5,138],[66,82],color="#555",lw=0.7,ls=(0,(3,2))); a.plot([130.5,138],[52,46],color="#555",lw=0.7,ls=(0,(3,2)))
a.plot([130.5,138],[38,42],color="#555",lw=0.7,ls=(0,(3,2))); a.plot([130.5,138],[24,6],color="#555",lw=0.7,ls=(0,(3,2)))
save(fig,"FigS_block_design")
