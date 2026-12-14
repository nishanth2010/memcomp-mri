import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hd_common.py")).read())
fig=plt.figure(figsize=(W2,4.35))
# ---------- (a) application flow ----------
ax=fig.add_axes([0,0.62,1,0.38]); ax.set_xlim(0,200); ax.set_ylim(0,40); ax.axis("off"); ax.set_aspect("equal")
ax.text(1,39,"(a)",fontsize=8,weight="bold",va="top")
# patient
cx=17
ax.add_patch(FancyBboxPatch((cx-8,9),16,13,boxstyle="round,pad=0,rounding_size=5",fc="#BFD9F2",ec="#4A7FB5",lw=0.9))
for i in range(5):
    for j in range(3): ax.add_patch(Circle((cx-6+i*3,11.5+j*3.3),0.45,fc="#3F74B0",ec="none"))
ax.add_patch(Ellipse((cx,26.5),8.6,10,fc="#EDC39C",ec="#A9774F",lw=0.8))
ax.add_patch(Wedge((cx,28),4.5,15,165,fc="#6B4A2E",ec="none"))
ax.add_patch(Polygon([(cx-2,21.6),(cx+2,21.6),(cx,19.2)],fc="#EDC39C",ec="none"))
cap(ax,cx,7,"Patient")
fat(ax,29,39,18,"#3AA6E0")
# MRI scanner
sx=56
ax.add_patch(FancyBboxPatch((sx-15,9),30,23,boxstyle="round,pad=0,rounding_size=4",fc="#F2F4F7",ec="#7A8696",lw=0.9))
ax.add_patch(Circle((sx,21),9.5,fc="#DDE3EA",ec="#7A8696",lw=0.9))
ax.add_patch(Circle((sx,21),5.4,fc="#33404F",ec="#7A8696",lw=0.8))
ax.add_patch(Rectangle((sx-19,14.6),27,2.2,fc="#9FB3C8",ec="#5F7286",lw=0.7))
ax.add_patch(Rectangle((sx-17,10.2),2,4.4,fc="#9FB3C8",ec="#5F7286",lw=0.6))
ax.add_patch(Circle((sx+11,28.5),1.1,fc="#3AA6E0",ec="none"))
cap(ax,sx,7,"MRI scanner")
fat(ax,73,82,18,"#222222")
# MRI slices
mx=96
def brain(x,y,s,t=True):
    ax.add_patch(Rectangle((x-s/2,y-s/2),s,s,fc="#0B0B0B",ec="#666",lw=0.6))
    ax.add_patch(Ellipse((x,y),s*0.72,s*0.86,fc="#6E6E6E",ec="#B8B8B8",lw=0.7))
    ax.add_patch(Ellipse((x,y),s*0.5,s*0.64,fc="#8C8C8C",ec="none"))
    ax.plot([x,x],[y-s*0.3,y+s*0.3],color="#4A4A4A",lw=0.5)
    if t: ax.add_patch(Circle((x+s*0.14,y+s*0.12),s*0.09,fc="#F2F2F2",ec="#CFCFCF",lw=0.4))
brain(mx-5,24,14); brain(mx,21,14); brain(mx+5,18,14)
cap(ax,mx,7,"T1c MRI slices")
fat(ax,111,120,18,"#2E8B3E")
# FPGA board
bx=135
ax.add_patch(FancyBboxPatch((bx-14,9.5),28,22,boxstyle="round,pad=0,rounding_size=1.2",fc="#2F8A4A",ec="#1D5E31",lw=0.9))
for (hx,hy) in [(bx-12,11.5),(bx+12,11.5),(bx-12,29.5),(bx+12,29.5)]: ax.add_patch(Circle((hx,hy),0.8,fc="#E9E9E9",ec="#999",lw=0.4))
ax.add_patch(Rectangle((bx-6,15),12,11,fc="#3A3A3A",ec="#111",lw=0.7))
ax.text(bx,20.5,"Zynq\nUS+",ha="center",va="center",fontsize=5.3,color="white",weight="bold")
for k in range(5): 
    ax.plot([bx-6.8,bx-6],[16+k*2.2]*2,color="#D8B640",lw=0.7); ax.plot([bx+6,bx+6.8],[16+k*2.2]*2,color="#D8B640",lw=0.7)
ax.add_patch(Rectangle((bx-12.5,24.5),4.5,4,fc="#E8C547",ec="#9C8226",lw=0.5))
ax.add_patch(Rectangle((bx+8,14),4,6,fc="#B9C3CC",ec="#6B7680",lw=0.5))
ax.add_patch(Rectangle((bx+8,23),4,3,fc="#202020",ec="none"))
ax.add_patch(Rectangle((bx-12,13),4,2.5,fc="#C9D3DC",ec="#6B7680",lw=0.4))
cap(ax,bx,7,"Edge FPGA\n(KV260 / ZCU104)")
fat(ax,150,159,18,"#9B1C1C")
# monitor
dx=180
ax.add_patch(FancyBboxPatch((dx-17,13),34,19,boxstyle="round,pad=0,rounding_size=1",fc="#24303D",ec="#111",lw=0.9))
ax.add_patch(Rectangle((dx-15.5,14.5),31,16,fc="#F7FAFC",ec="none"))
ax.add_patch(Polygon([(dx-3,13),(dx+3,13),(dx+4.5,10),(dx-4.5,10)],fc="#5A6570",ec="none"))
for i,(lab,v,c) in enumerate([("Glioma",0.12,"#B0BCC8"),("Mening.",0.81,"#2E8B3E"),("Pituitary",0.07,"#B0BCC8")]):
    y=27-i*4.2; ax.text(dx-14.5,y,lab,fontsize=5,va="center")
    ax.add_patch(Rectangle((dx-5,y-1.2),17*v,2.4,fc=c,ec="none")); ax.add_patch(Rectangle((dx-5,y-1.2),17,2.4,fc="none",ec="#C8D0D8",lw=0.4))
cap(ax,dx,7,"Point-of-care report")
ax.text(dx,33.3,"illustrative display",fontsize=4.6,style="italic",color="#666",ha="center")
# ---------- (b) system dataflow ----------
bx_=fig.add_axes([0,0,1,0.62]); a=bx_; a.set_xlim(0,200); a.set_ylim(0,70); a.axis("off")
a.text(1,69.5,"(b)",fontsize=8,weight="bold",va="top")
# PS group
grp(a,2,5,46,60,"PS: ARM Cortex-A53 (PYNQ)",key="beige",tcol="#B22222")
blk(a,6,45,38,10,"QUBO builder (local data)\n$R_{i,b}$, $D_{ij}$, $C_{i,b}$;  $n$ = 192",key="yellow")
blk(a,6,33,38,10,"Clause encoder\nexact weighted MAX-2-SAT\n($M$ = 36,864 clauses)",key="orange")
blk(a,6,19.5,38,9.5,"Chunked DMM control\nrestarts without LTM",key="grey")
blk(a,6,8,38,8,"MLP re-fit (352 weights)",key="pink")
ln(a,[(25,45),(25,43)]); ln(a,[(25,33),(25,29)]); 
# AXI
a.add_patch(Rectangle((51,10),5,50,fc=P["teal"][0],ec=P["teal"][1],lw=0.9))
a.text(53.5,35,"AXI4-Lite",rotation=90,ha="center",va="center",fontsize=6.2,weight="bold")
# PL inference group
grp(a,59,42,139,25,"Programmable Logic: inference path (every image; DPU in its own overlay)",key="mint",tcol="#1E7B34")
blk(a,63,47,27,12,"DPU B4096, INT8\nResNet-18 (frozen)\nPYNQ-DPU overlay",key="orange")
blk(a,95,47,20,12,"GAP\n$f\\in\\mathbb{R}^{512}$",key="blue")
blk(a,120,47,25,12,"Mask +\nrequantise\n$K$ = 8, 1–3 bit",key="green")
blk(a,150,47,26,12,"Integer MLP core\n$K$→32→3\n24-bit acc.",key="pink")
trap(a,180,48.3,15,9,"G | M | P",key="lav",fs=5.8,down=True)
for x1,x2 in [(90,95),(115,120),(145,150),(176,180.5)]: ln(a,[(x1,53),(x2,53)],lw=0.9)
a.text(125.5,44.6,"≈24 vs. 4,096 feature bits",fontsize=5.3,ha="left",style="italic",color="#1E5E2E")
a.text(167,44.6,"47× fewer weights",fontsize=5.3,ha="center",style="italic",color="#8B3A36")
# PL DMM group
grp(a,59,4,139,30,"Programmable Logic: fixed-point DMM core ($P$ lanes, on re-selection)",key="lav",tcol="#5B3C8C")
blk(a,63,9,22,16,"Clause RAM\n$P$ × $G$ groups\n(URAM / BRAM)",key="yellow")
blk(a,90,9,22,16,"$P$ clause units\n$C_m$, $G_m$, $R_m$\n3-stage pipe",key="pink")
blk(a,117,9,24,16,"State memories\n$v$ Q2.14\n$x_s$ Q1.15,  $x_l$ Q10.22",key="blue")
blk(a,146,9,22,16,"Euler update\n$dt=2^{-k}$\n(adaptive)",key="green")
blk(a,173,9,21,16,"Energy check\nbest $x^{*}$, $E^{*}$",key="orange")
for x1,x2 in [(85,90),(112,117),(141,146),(168,173)]: ln(a,[(x1,17),(x2,17)],lw=0.9)
a.text(128.5,6.2,"KV260: $P$ = 32 @ 71.43 MHz      ZCU104: $P$ = 64 @ 75 MHz",fontsize=5.6,ha="center",weight="bold",color="#5B3C8C")
# PS<->PL arrows
ln(a,[(44,38),(51,38)]); ln(a,[(56,17),(63,17)],c="#5B3C8C")
ln(a,[(44,24),(51,24)]); 
# mask feedback (curvy)
ln(a,[(190,25),(190,37),(123,37),(123,47)],c="#D4A900",lw=1.6)
a.text(156,39.3,"mask $x^{*}$",fontsize=5.8,ha="center",weight="bold",color="#8A6D00")
# calibration input

save(fig,"Fig1_system_overview")
