import json, os
os.environ["CAND_FILE"]="candidates_recent_clean.csv"
import case_study as C
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":6.5,"font.family":"serif","pdf.fonttype":42})
js=json.load(open("case_study.json"))
rows=C.load_rows("candidates_recent_clean.csv"); g,meta=C.build(rows)
blocked=set(js["summary"]["CVaR (ours)"]["modal"])
pos={0:(1.5,6),1:(5,6),2:(8.5,6),3:(0.8,5),4:(2.6,5),5:(4.4,5),6:(6.2,5),7:(8.0,5),8:(3.5,4),9:(7.0,4),10:(2.0,3),11:(5.0,3),12:(8.0,3),13:(5.0,2),14:(2.0,1),15:(5.0,1),16:(8.0,1),17:(0.5,0),18:(2.2,0),21:(3.9,0),19:(5.6,0),20:(7.3,0),22:(9.0,0)}
lab={0:"E1\nphishing",1:"E2\nvendor",2:"E3\nlaptop",3:"Office\nPC",4:"Collab.",5:"Admin\nPC",6:"ERP",7:"Ent.\nDB",8:"DMZ\nrouter",9:"DMZ\nhist.",10:"SCADA",11:"Eng.\nWS",12:"MES",13:"Cell\nrouter",14:"PLC A",15:"PLC B",16:"PLC C",17:"CNC-1",18:"CNC-2",19:"CNC-3",20:"Robot",21:"Furnace",22:"Conv."}
fig,ax=plt.subplots(figsize=(7.1,3.7))
for a,(i,j) in enumerate(g["arcs"]):
    bl=C.arcname(g,a) in blocked
    (x1,y1),(x2,y2)=pos[i],pos[j]
    ax.annotate("",xy=(x2,y2+0.2),xytext=(x1,y1-0.2),arrowprops=dict(arrowstyle="-|>",lw=1.7 if bl else 0.4,color="#c0392b" if bl else "0.65",shrinkA=0,shrinkB=0,mutation_scale=5),zorder=1)
    if bl: ax.text((x1+x2)/2,(y1+y2)/2,"×",color="#c0392b",fontsize=11,ha="center",va="center",fontweight="bold",zorder=2)
for j,(x,y) in pos.items():
    ent=j in C.ENT
    if ent: fc=(1,1,1); txt="k"
    else:
        e=g["ncve"][j]["epss"]; v=1-min(0.85,0.15+0.7*np.sqrt(e)); fc=(v,v,v); txt="k" if v>0.5 else "w"
    ax.scatter([x],[y],s=760 if j not in C.TGT else 820,marker="s" if j in C.TGT else "o",facecolor=fc,edgecolor="k",linestyle="--" if ent else "-",linewidth=0.7,zorder=3)
    ax.text(x,y,lab[j],ha="center",va="center",fontsize=4.3,zorder=4,color=txt,linespacing=0.95)
    if j in C.TGT: ax.text(x,y-0.52,f"loss {int(g['loss'][C.TGT.index(j)])}",ha="center",fontsize=4.6,color="0.25")
for y,t in [(6,"Entry points"),(5,"L4 enterprise IT"),(4,"L3.5 DMZ"),(3,"L3 site operations"),(2,"L2 cell network"),(1,"L1 controllers"),(0,"L0 machines (targets)")]:
    ax.text(-0.9,y,t,ha="right",va="center",fontsize=5.6,style="italic")
ax.text(9.6,-0.85,"node shade: EPSS of its CVE (darker = higher);  red × = arc blocked by the CVaR plan",ha="right",fontsize=5,color="0.25")
ax.set_xlim(-3.2,9.9); ax.set_ylim(-0.9,6.5); ax.axis("off")
fig.tight_layout(pad=0.2); fig.savefig("figs/fig_case.pdf"); print("ok")
