import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Arc, Polygon
OUT="figures_real"

# ---------------- Pareto figure (alpha from 10) ----------------
d=json.load(open("results_real.json"))["OneWeb"]["summary"]
al=[10,20,25,30,35,40,45,50,60,75,100]
x=[d[f"alpha={a}"]["sat_ho"][0] for a in al]; y=[d[f"alpha={a}"]["rate"][0] for a in al]
xe=[d[f"alpha={a}"]["sat_ho"][1] for a in al]; ye=[d[f"alpha={a}"]["rate"][1] for a in al]
fig,ax=plt.subplots(figsize=(3.45,2.9))
ax.errorbar(x,y,xerr=xe,yerr=ye,fmt="-o",ms=3,lw=1,color="#2a9d8f",capsize=1.5,elinewidth=0.6,label=r"Proposed, $\alpha$ sweep ($H$=3)")
for a,xx,yy in zip(al,x,y):
    if a in (10,100):
        ax.annotate(rf"$\alpha$={a}",(xx,yy),textcoords="offset points",xytext=(5,-9) if a==100 else (4,3),fontsize=6)
for a,mk,lab in ((20,"o",r"$\alpha$=20 (main)"),(35,"D",r"$\alpha$=35 (secondary)")):
    i=al.index(a)
    ax.plot(x[i],y[i],mk,ms=7,mfc="none",mec="k",mew=1.1)
    ax.annotate(lab,(x[i],y[i]),textcoords="offset points",xytext=(8,-10) if a==20 else (18,10),fontsize=6,arrowprops=dict(arrowstyle="-",lw=.4,color="k") if a==35 else None)
pts={"Nearest + BO":("#4c72b0","s"),"Max C/N$_0$ + BO":("#dd8452","s"),"MVT + BO":("#c44e52","^"),"TEG-DP + BO":("#8172b3","v")}
keys={"Nearest + BO":"Nearest + back-off","Max C/N$_0$ + BO":"Max C/N0 + back-off","MVT + BO":"MVT + back-off","TEG-DP + BO":"TEG-DP + back-off"}
for k,(c,m) in pts.items():
    s=d[keys[k]]
    ax.errorbar(s["sat_ho"][0],s["rate"][0],xerr=s["sat_ho"][1],yerr=s["rate"][1],fmt=m,ms=5,color=c,capsize=1.5,elinewidth=0.6,label=k)
ax.set_xscale("log"); ax.set_xticks([100,200,500,1000]); ax.set_xticklabels(["100","200","500","1000"])
ax.set_xlim(80,2000)
ax.set_xlabel("Satellite handovers per run"); ax.set_ylabel("Mean rate (Mbps)")
ax.grid(alpha=.3,lw=.5); ax.legend(fontsize=5.5,loc="upper left",frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_pareto_oneweb.png",dpi=300); fig.savefig(f"{OUT}/fig_pareto_oneweb.pdf")
plt.close(fig)

# ---------------- Overview figure ----------------
fig=plt.figure(figsize=(7.2,2.9)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,72); ax.set_ylim(0,29); ax.axis("off")
cx,cy=18,-4; R=12.5; R2=R+14
th=np.linspace(np.deg2rad(40),np.deg2rad(140),300)
# earth (clipped to the left panel)
ex=cx+R*np.cos(th); ey=cy+R*np.sin(th)
ax.add_patch(Circle((cx,cy),R,fc="#dfeede",ec="#6b8f71",lw=2,zorder=2,alpha=.9))
ox=cx+R2*np.cos(th); oy=cy+R2*np.sin(th)
ax.plot(ox,oy,color="#999",lw=.8,ls=(0,(4,3)),zorder=1)
angs=[56,73,90,107,124]
sats=[(cx+R2*np.cos(np.deg2rad(a)),cy+R2*np.sin(np.deg2rad(a))) for a in angs]
def sat(p,c):
    ax.add_patch(plt.Rectangle((p[0]-0.8,p[1]-0.45),1.6,0.9,color=c,zorder=6))
    ax.add_patch(plt.Rectangle((p[0]-2.3,p[1]-0.22),1.4,0.44,color=c,alpha=.7,zorder=6))
    ax.add_patch(plt.Rectangle((p[0]+0.9,p[1]-0.22),1.4,0.44,color=c,alpha=.7,zorder=6))
ux,uy=cx,cy+R+0.2
for i,p in enumerate(sats):
    if i==2: ax.plot([ux,p[0]],[uy,p[1]],color="#d1495b",lw=1.8,zorder=4)
    else: ax.plot([ux,p[0]],[uy,p[1]],color="#7f8c8d",lw=.7,ls=(0,(3,3)),zorder=3)
    sat(p,"#d1495b" if i==2 else "#9aa5b1")
ax.plot([ux],[uy],marker="^",ms=8,color="#264653",zorder=7)
ax.text(ux+1.0,uy-2.1,"user",fontsize=7,zorder=8)
ax.text(sats[2][0]+0.8,12.0,"serving link",fontsize=7,color="#d1495b")
ax.text(2.0,10.3,"candidate links",fontsize=6.5,color="#555",ha="left")
ax.annotate("",xy=(sats[2][0]+2.0,sats[2][1]+2.0),xytext=(sats[1][0]-2.0,sats[1][1]+2.0),arrowprops=dict(arrowstyle="<-",color="#444",lw=.9),zorder=8)
ax.text((sats[1][0]+sats[2][0])/2,sats[2][1]+3.1,"satellite motion",fontsize=6.5,ha="center",color="#444")
ax.text(1,27.3,"(a) LEO geometry and handover",fontsize=7.5,weight="bold")
ax.text(1.2,1.0,"handover = change of serving satellite\nbetween consecutive served slots",fontsize=6.3,color="#335")
bx=[("TLE + SGP4","Skyfield: geometry, visibility,\nelevation per slot"),
    ("Score $\\Psi_{u,s,b}$","$\\rho R_{now}+(1-\\rho)\\bar R_{H}-\\alpha\\,\\mathbb{1}[\\mathrm{change}]$"),
    ("Greedy association","1 link / user, 1 user / beam slot"),
    ("Power back-off","$P=\\min\\{P_{share},P_{req}(\\max\\{r_{min},0.85R_{full}\\})\\}$"),
    ("Metrics","Sat-HO, rate, P5, Jain, energy, availability")]
x0=38; w=33; h=3.7; gap=1.05; top=25.2
ax.text(x0,27.3,"(b) Processing chain of the evaluated heuristic",fontsize=7.5,weight="bold")
for i,(t,sub) in enumerate(bx):
    yy=top-i*(h+gap)
    ax.add_patch(FancyBboxPatch((x0,yy-h),w,h,boxstyle="round,pad=0.02,rounding_size=0.5",fc="#fdeee9" if i in (1,3) else "#eef3f7",ec="#555",lw=.7))
    ax.text(x0+0.8,yy-1.1,t,fontsize=7,weight="bold",va="center")
    ax.text(x0+0.8,yy-2.6,sub,fontsize=5.8,va="center",color="#333")
    if i<len(bx)-1:
        ax.annotate("",xy=(x0+w/2,yy-h-gap+0.05),xytext=(x0+w/2,yy-h-0.02),arrowprops=dict(arrowstyle="-|>",color="#555",lw=.8))
fig.savefig(f"{OUT}/fig_overview.png",dpi=300); fig.savefig(f"{OUT}/fig_overview.pdf")
print("done")
