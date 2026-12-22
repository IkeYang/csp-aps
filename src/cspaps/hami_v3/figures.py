"""Rebuild the eight Hami APS meeting figures from retained data (PDF + 300 dpi PNG)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager, ticker, colors
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from .common import OUT, NAMES, NOTE, csv_out
from .afd import resolve
from .events import EVENT

FIG=OUT/"figures"
BLUE="#0072B2"
TEAL="#008569"
PINK="#B45D91"
ORANGE="#CC6600"
RED="#C43F24"
GOLD="#E69F00"
BLACK="#162F42"
GREY="#50687A"
PALE="#DCE7EB"
PAL=[RED,ORANGE,TEAL,BLUE,PINK]
FILES=["01-severity","02-shape","03-reoptimization","04-e1","05-sources",
       "06-unwrapped","07-timeline","08-latency"]
FONT="Noto Sans CJK SC"


def configure():
    global FONT
    candidates={f.name for f in font_manager.fontManager.ttflist}
    FONT=next((f for f in ("Noto Sans CJK SC","Noto Sans CJK JP","Microsoft YaHei",
                            "PingFang SC","Source Han Sans SC","SimHei","Droid Sans Fallback") if f in candidates),
              "DejaVu Sans")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":[FONT,"DejaVu Sans"],
        "font.size":11,"axes.labelsize":11,"axes.titlesize":12,"axes.titleweight":"bold",
        "axes.titlelocation":"left","axes.titlepad":11,"axes.spines.top":False,
        "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
        "axes.labelcolor":GREY,"text.color":BLACK,"xtick.color":GREY,"ytick.color":GREY,
        "axes.unicode_minus":False,"xtick.major.size":0,"ytick.major.size":0,
        "axes.axisbelow":True,"grid.color":PALE,"grid.linewidth":.75,
        "legend.frameon":False,"legend.fontsize":10,"pdf.fonttype":42,"ps.fonttype":42,
        "savefig.facecolor":"white","figure.facecolor":"white","lines.linewidth":2.3})


def stamp(n,title,subtitle,foot):
    f=plt.figure(figsize=(12,7.2))
    f.text(.055,.925,f"{n:02d}",fontsize=17,color=BLUE,weight="bold")
    f.text(.111,.925,title,fontsize=19,color=BLACK,weight="bold")
    f.text(.055,.869,subtitle,fontsize=11,color=GREY)
    f.add_artist(Line2D([.055,.959],[.842,.842],color=PALE,lw=1.1,transform=f.transFigure))
    f.add_artist(Line2D([.055,.959],[.083,.083],color=PALE,lw=1.1,transform=f.transFigure))
    f.text(.055,.037,foot,fontsize=9.3,color=GREY)
    f.text(.96,.037,NOTE,fontsize=9.3,color=ORANGE,ha="right")
    return f


def grid(ax):
    ax.grid(axis="y")
    ax.tick_params(pad=6)


def save(f,n,book):
    f.savefig(FIG/(FILES[n-1]+".png"),dpi=300)
    f.savefig(FIG/(FILES[n-1]+".pdf"))
    book.savefig(f)
    plt.close(f)


def curves(book,shape=False):
    n=2 if shape else 1
    title="相同屏面平均值，受限高度随形状改变" if shape else "五档 P3 曲线从严到宽，屏面平均值相差 150 kW/m²"
    caption=("S3　·　平均 1,000 kW/m²　·　β = 0.10　·　五种分布均以物理面积积分归一" if shape else
             "P3　·　β = 0.10　·　全场 16 屏　·　叠加 S3-P0 原型常数线")
    f=stamp(n,title,caption,"解析曲线，热状态修正关闭。图中为原始入射限值，未扣裕度。")
    ax=f.add_axes([.104,.20,.61,.55])
    ax.set_title("原始入射 AFD  (kW/m²)")
    ax.grid()
    x=np.linspace(0,1,401)
    label=["P0  恒定","P1  下严","P2  上严","P3  端严","P4  中严"] if shape else (
        ["S1  严苛","S2  偏严","S3  中等","S4  偏宽","S5  宽松"])
    styles=["--","-","-","-","-"] if shape else ["-"]*5
    for i in range(5):
        code="S3-P"+str(i) if shape else f"S{i+1}-P3"
        y=resolve(code).shape(0,x)
        col=([BLACK,BLUE,ORANGE,TEAL,PINK] if shape else PAL)[i]
        ax.plot(x,y,color=col,ls=styles[i],zorder=3,label=code)
        ax.scatter(x[::100],y[::100],s=30,c=col,edgecolors="white",linewidths=.7,zorder=4)
        y0=.68-.082*i
        f.add_artist(Line2D([.754,.787],[y0+.006]*2,transform=f.transFigure,color=col,lw=2.7,ls=styles[i]))
        f.text(.798,y0,label[i],color=col,fontsize=11,weight="bold")
        f.text(.949,y0,f"{y[200]:,.0f}" if y[200]==int(y[200]) else f"{y[200]:,.1f}",
               ha="right",fontsize=11)
    if not shape:
        ax.axhline(1000,color=BLACK,ls=(0,(5,4)),lw=1.55)
        f.text(.755,.222,"- - -   原型  S3-P0",fontsize=10.5,color=BLACK)
    f.text(.754,.75,"形状" if shape else "档位",color=GREY,fontsize=10)
    f.text(.949,.75,"屏中限值",ha="right",color=GREY,fontsize=10)
    ax.set_xlim(-.016,1.016)
    ax.set_xticks([0,.25,.5,.75,1],["屏底  0%","25%","屏中  50%","75%","屏顶  100%"])
    ax.set_xlabel("归一化高度 u  ·  从下向上",labelpad=10)
    ax.set_ylim((880,1120) if shape else (580,1410))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(50 if shape else 100))
    save(f,n,book)


def compare(book):
    df=pd.read_csv(OUT/"afd_comparison.csv").set_index("experiment")
    f=stamp(3,"固定镜单在 S1、S2 超限，重新选镜可恢复可行性",
        "A / B　·　P3　·　β = 0.10　·　全屏　·　2026-06-21 13:42 北京时间　·　DNI 800 W/m²",
        "叉号标出超限诊断值。功率按 192 × 48 积分，复核覆盖三级网格及两路出口。")
    x=np.arange(5)
    for i,(column,name,ylim) in enumerate([("power_mw","全场吸收光功率  (MW)",(264,365)),
                                           ("online","投入镜数  (面)",(11900,14850))]):
        ax=f.add_axes([.094+i*.477,.23,.37,.50])
        grid(ax)
        ax.set_title(name)
        old=df.loc[[f"A-S{k}-P3" for k in range(1,6)]]
        new=df.loc[[f"B-S{k}-P3" for k in range(1,6)]]
        ax.plot(x,old[column],color=GREY,ls="--",lw=1.45)
        good=old.feasible.to_numpy()
        ax.scatter(x[good],old[column][good],edgecolors=GREY,facecolors="white",s=55,zorder=3,lw=1.5)
        ax.scatter(x[~good],old[column][~good],c=RED,marker="x",s=75,lw=2,zorder=5)
        ax.plot(x,new[column],color=TEAL,marker="o",ms=7)
        for j,val in enumerate(new[column]):
            ax.annotate(f"{val:,.0f}" if i else f"{val:,.2f}",(j,val),xytext=(0,10),
                        textcoords="offset points",ha="center",fontsize=10,color=TEAL)
        ax.annotate(f"{old.iloc[0][column]:,.0f}" if i else f"{old.iloc[0][column]:,.2f}",
                    (0,old.iloc[0][column]),xytext=(0,11),textcoords="offset points",
                    ha="center",color=GREY,fontsize=10)
        ax.set_xticks(x,[f"S{k}\n{550+150*k:,}" for k in range(1,6)])
        ax.set_xlabel("P3 面积平均值  (kW/m²)",labelpad=7)
        ax.set_xlim(-.35,4.35)
        ax.set_ylim(*ylim)
        if i:
            ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    f.legend(handles=[Line2D([],[],color=TEAL,marker="o",label="B  独立重算"),
             Line2D([],[],color=GREY,marker="o",ls="--",mfc="white",label="A  冻结 B00"),
             Line2D([],[],color=RED,marker="x",ls="",ms=8,label="A  未通过")],ncol=3,
             loc="center",bbox_to_anchor=(.66,.792))
    save(f,3,book)


def points(book):
    df=pd.read_csv(OUT/"static_compare.csv").set_index(["experiment","method"])
    f=stamp(4,"E1 双点收益取决于其他 15 区的背景",
         "E1-B00 与 E1-S*-P3　·　共同方位 11.640°　·　7 个候选高度　·　800 W/m²　·　每行只改变 E1",
         "S1* 单独使用扩区重算背景。S1、S2 冻结原背景时已超限，功率留空。")
    groups=["E1-B00","E1-S1-P3","E1-S2-P3","E1-S3-P3","E1-S4-P3","E1-S5-P3","E1-expanded-S1-P3"]
    label=["S3-P0","S1-P3","S2-P3","S3-P3","S4-P3","S5-P3","S1-P3*"]
    methods=["G","H1","H2","H7"]
    colours=[GREY,BLUE,TEAL,ORANGE]
    y=np.arange(len(groups))[::-1]
    for j,(title,left,width) in enumerate([("吸收功率  (MW)",.127,.25),("E1 撤镜  (面)",.435,.19),
                                          ("实际使用的瞄准高度  (m)",.69,.255)]):
        ax=f.add_axes([left,.175,width,.547])
        ax.set_title(title)
        ax.set_yticks(y,label if j==0 else [""]*len(y))
        ax.tick_params(axis="y",pad=11)
        ax.set_ylim(-.52,6.52)
        ax.grid(axis="x")
        for pos,g in zip(y,groups):
            if not df.loc[(g,"G"),"feasible"]:
                ax.axhspan(pos-.46,pos+.46,color="#F9EAE4")
                ax.text(.5,pos, "背景超限" if not j else "—",color=RED,fontsize=10,ha="center",
                        va="center",transform=ax.get_yaxis_transform())
                continue
            for k,method in enumerate(methods):
                d=df.loc[(g,method)]
                yy=pos+(.28-.19*k)
                if j==2:
                    xs=np.array([float(v) for v in d.heights_m.split("|")])
                    ax.scatter(xs,np.full(len(xs),yy),s=17,marker="o",color=colours[k],zorder=3)
                else:
                    v=d.power_mw if j==0 else d.e1_off
                    ax.scatter([v],[yy],s=17,marker="o",color=colours[k],zorder=3)
                    if k in (1,2):
                        ax.annotate(f"{v:.2f}" if j==0 else f"{v:.0f}",(v,yy),
                           xytext=((-6 if k==1 else 6),-2),textcoords="offset points",
                           ha="right" if k==1 else "left",fontsize=8.4,color=colours[k])
        if j==0:
            ax.set_xlim(267,350)
        elif j==1:
            ax.set_xlim(-52,346)
        else:
            ax.set_xticks([194,197,200,203,206])
            ax.set_xlim(193.5,206.5)
    f.legend(handles=[Line2D([],[],marker="o",ls="",color=c,label=method)
             for method,c in zip(["G  六组比例","H1  单点逐镜","H2  最多两点","H7  最多七点"],colours)],
             ncol=4,loc="center",bbox_to_anchor=(.62,.79))
    save(f,4,book)


def sources(book):
    matrix=pd.read_csv(OUT/"power_matrix.csv")
    sub=matrix[matrix.experiment=="B00-static"].pivot(index="source",columns="panel",values="intercept_kw")
    M=sub.loc[NAMES,NAMES].to_numpy()/1000.
    f=stamp(5,"跨屏功率分布与单格热点的来源不同",
        "左图为 B00 静态 APS 截获功率　·　右图为 B00-hold 第 300 秒旧点旧镜单　·　S3-P0",
        "矩阵按 192 × 48 面积积分。热点按 384 × 96 逐镜回算，E2 超出复核线。")
    ax=f.add_axes([.09,.19,.42,.59])
    ax.set_title("来源扇区 → 接收管屏  (MW)")
    im=ax.imshow(M,aspect="auto",cmap="Blues",interpolation="nearest",norm=colors.PowerNorm(.5))
    ax.set_xticks(np.arange(16),NAMES,fontsize=8.4)
    ax.set_yticks(np.arange(16),NAMES,fontsize=8.4)
    ax.set_ylabel("来源扇区")
    ax.set_xlabel("接收管屏",labelpad=6)
    for i,j in zip(*np.where(M>=1)):
        ax.text(j,i,f"{M[i,j]:.1f}",color="white" if M[i,j]>.39*M.max() else BLACK,
                ha="center",va="center",fontsize=7)
    f.colorbar(im,cax=f.add_axes([.523,.19,.012,.59])).ax.tick_params(labelsize=8)
    h=pd.read_csv(OUT/"hotspot_sources.csv")
    sub=h.query("experiment=='B00-hold' and metric=='q' and grid=='384×96'").sort_values("share",ascending=False)
    top=sub.head(5).iloc[::-1]
    bx=f.add_axes([.641,.412,.29,.337])
    bx.set_title("E2 热点入射贡献  (kW/m²)")
    bx.barh(top.sector,top.release_kw_m2,.56,color=[BLUE]*4+[TEAL])
    bx.grid(axis="x")
    bx.set_xlim(0,top.release_kw_m2.max()*1.65)
    for i,r in enumerate(top.itertuples()):
        bx.annotate(f"{r.release_kw_m2:,.2f}  ({r.share:.1%})",(r.release_kw_m2,i),
                    textcoords="offset points",xytext=(5,-3),fontsize=9)
    first=sub.iloc[0]
    f.text(.61,.284,f"热点  {first.q_kw_m2:,.2f}     复核线  {first.check_kw_m2:,.0f}  kW/m²",fontsize=11)
    f.text(.61,.215,f"须削减  {first.shortfall_kw_m2:,.2f}  kW/m²  ·  {first.share_needed:.2%}",
           fontsize=13,weight="bold",color=RED)
    f.text(.61,.155,f"方位 {first.az_deg:.3f}°　标高 {first.z_m:.3f} m",fontsize=10,color=GREY)
    save(f,5,book)


def unwrapped(book):
    check=pd.read_csv(OUT/"static"/"B-S3-P3"/"grids.csv").iloc[2]
    f=stamp(6,f"审计网格最高入射在 {check.q_panel}，最紧复核位置在 {check.check_ratio_panel}",
        "B-S3-P3　·　800 W/m²　·　β = 0.10　·　审计网格 768 × 192　·　全周通过复核线",
        "白圈与黑圈标注极值。以北向屏缝为起点，向右按顺时针展开，纵轴为标高。")
    with np.load(OUT/"static"/"B-S3-P3"/"static.npz") as data:
        q=data["q2"].reshape(192,768)
        l=data["l2"].reshape(192,768)
    for j,(name,field,cmap,vmin,vmax,marker) in enumerate([
        ("入射通量  (kW/m²)",q,"viridis",0,1000,"max"),
        ("原始 AFD  (kW/m²)",l,"cividis",900,1050,None),
        ("复核线利用率  (%)",100*q/(.95*l),"magma",0,100,"max"),
        ("剩余容量  (kW/m²)",.95*l-q,"viridis_r",0,1000,"min")]):
        left=.096+.469*(j%2)
        base=.515-.345*(j//2)
        ax=f.add_axes([left,base,.336,.224])
        ax.set_title(name)
        im=ax.imshow(field,extent=(0,16,192.155,207.845),aspect="auto",origin="lower",
                     vmin=vmin,vmax=vmax,interpolation="nearest",cmap=cmap)
        ax.set_xticks(np.arange(16)+.5,NAMES,fontsize=7.8)
        ax.set_yticks([194,197,200,203,206])
        ax.tick_params(axis="y",labelsize=9)
        if not j%2:
            ax.set_ylabel("标高 (m)")
        for x in range(1,16):
            ax.axvline(x,lw=.5,color="white",alpha=.5)
        if marker:
            k=np.argmin(field) if marker=="min" else np.argmax(field)
            y,x=np.unravel_index(k,field.shape)
            for color,size in [(BLACK,72),("white",50)]:
                ax.scatter((x+.5)/48,192.155+(y+.5)*15.69/192,s=size,facecolors="none",
                           edgecolors=color,linewidths=1.2,clip_on=False)
            ax.text(1,1.096,f"{NAMES[x//48]}  {field[y,x]:.2f}",ha="right",transform=ax.transAxes,
                  fontsize=9.7,color=TEAL)
        f.colorbar(im,cax=f.add_axes([left+.01+.336,base,.012,.224])).ax.tick_params(labelsize=8.7)
    save(f,6,book)


def timeline(book):
    root=EVENT/"E-S3-P0"/"E-S3-P0-D3"
    d=pd.read_csv(root/"timeline.csv")
    m=pd.read_csv(root/"batches.csv")
    a=pd.read_csv(root/"decisions.csv")
    r=pd.read_csv(root/"event_summary.csv").iloc[0]
    f=stamp(7,"云散瞬间已越线，D3 在首批动作生效后恢复",
      f"E-S3-P0-D3　·　E2 调点 / 全场投撤　·　阶跃恢复　·　额外延迟 1 s　·　越线 {r.over_s:.3f} s",
      "两路温度取五档库存的包络。光斑按端点切换，扫掠轨迹待校核。")
    t=d.time_s
    left=.103
    options=[("入射 (kW/m²)",[("全场峰值",d.peak_kw,BLUE),("复核线",d.tight_L*.95,RED),
                 ("原始 AFD",d.tight_L,GREY)]),("流量 (kg/s)",[("A 路",d.flow_a,BLUE),("B 路",d.flow_b,ORANGE)]),
             ("出口 (℃)",[("A 路",d.peak_a_c,BLUE),("B 路",d.peak_b_c,ORANGE),
                        ("筛查线",np.full(len(d),565.),RED)])]
    for j,(label,series) in enumerate(options):
        ax=f.add_axes([left,.60-.215*j,.54,.15])
        grid(ax)
        ax.axvline(0,color=GREY,ls=":",lw=1.25)
        for name,y,c in series:
            ax.plot(t,y,color=c,lw=1.8 if c!=RED else 1.15,ls="--" if c in (RED,GREY) else "-",label=name)
        ax.set_xlim(-60,240)
        ax.set_xticks(np.arange(-60,241,30))
        ax.set_ylabel(label,fontsize=10)
        ax.tick_params(labelsize=9)
        if j<2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("相对云散时间  (s)",labelpad=3)
        ax.legend(ncol=3,loc="lower left",bbox_to_anchor=(0,.97),fontsize=8.5,borderaxespad=0)
    ax=f.add_axes([.711,.52,.235,.214])
    ax.set_title("云散前后 2 秒  (kW/m²)",fontsize=11)
    ax.plot(t,d.peak_kw,color=BLUE,lw=1.8)
    ax.axhline(950,color=RED,lw=1.2,ls="--")
    ax.axhline(1000,color=GREY,lw=1,ls=":")
    ax.axvspan(0,r.first_effective_s,color="#F6DCD0",alpha=.75)
    ax.set_xlim(-.25,1.75)
    ax.set_ylim(870,1290)
    ax.set_xticks([0,.5,1,1.5])
    ax.tick_params(labelsize=9)
    ax.annotate(f"{r.peak_kw:.1f}",(.6,r.peak_kw),xytext=(0,-16),textcoords="offset points",
                ha="center",color=RED,fontsize=10)
    row=a[a.observed>0].iloc[0]
    batch=m[m.after_cloud].iloc[0]
    for j,(stage,value) in enumerate([("云散 / 首次检测",f"0 / {row.sample_s:.3f}"),("数据到达",f"{row.arrived_s:.4f}"),
                 ("求解结束",f"{row.solve_end_s:.4f}"),("整镜复核 / 发出",f"{row.verify_end_s:.4f}"),
                 ("指令送达 / 起转",f"{batch.turn_start_s:.4f}"),("光斑切换",f"{batch.leave_s:.4f}"),
                 ("收到回执",f"{batch.ack_s:.4f}")]):
        c=RED if j==5 else BLACK
        f.text(.698,.424-j*.044,stage,color=c,fontsize=10)
        f.text(.95,.424-j*.044,value+" s",color=c,fontsize=10,ha="right")
    save(f,7,book)


def latency(book):
    df=pd.read_csv(OUT/"recovery_summary.csv")
    f=stamp(8,"预留能改变阶跃云散结果，边界随 AFD 场景移动",
        "D4　·　相位为采样后 0.001 s　·　E2 调点 / 全场投撤　·　五档库存共同复核　·　−60 至 720 s",
        "预留比例针对从实测到晴空的增量，控制器仍按原 AFD 复核。仅展示共同扫描点。")
    delays=[0,1,3,5,10,15]
    levels=[.05,.10,.15,.2,.25,.3,.4,.6,.8,1.]
    for i,scenario in enumerate(["S1-P3","S3-P3","S5-P3"]):
        sub=df[(df.category=="reserve")&(df.phase==.001)&df.experiment.str.startswith("R-E-"+scenario+"-")]
        select=sub[sub.delay.isin(delays)]
        m=select.pivot(index="reserve",columns="delay",values="passed").loc[levels,delays].to_numpy(float)
        if np.isnan(m).any():
            raise ValueError("Missing event")
        ax=f.add_axes([.104+.302*i,.222,.242,.50])
        ax.set_title(scenario+"　·　"+str(int(m.sum()))+" / "+str(m.size)+" 通过")
        ax.imshow(m,cmap=colors.ListedColormap(["#F5DCD2","#107869"]),vmin=0,vmax=1,origin="lower",aspect="auto")
        for j,k in np.ndindex(m.shape):
            ax.text(k,j,"●" if m[j,k] else "×",ha="center",va="center",
                    fontsize=10,color="white" if m[j,k] else RED)
        ax.set_xticks(np.arange(6),delays)
        ax.set_xticks(np.arange(-.5,6,1),minor=True)
        ax.set_yticks(np.arange(10),[f"{level:.0%}" for level in levels] if not i else [""]*10)
        ax.set_yticks(np.arange(-.5,10,1),minor=True)
        ax.tick_params(which="minor",length=0)
        ax.set_axisbelow(False)
        ax.grid(which="minor",color="white",lw=1.2)
        ax.set_xlabel("额外执行延迟 (s)",labelpad=6)
        if i==0:
            ax.set_ylabel("晴空恢复预留比例")
    f.legend(handles=[Patch(color="#107869",label="通过"),Patch(color="#F5DCD2",label="失败或未完成")],
             ncol=2,loc="center",bbox_to_anchor=(.77,.797))
    save(f,8,book)


def make_figures():
    configure()
    FIG.mkdir(parents=True,exist_ok=True)
    with PdfPages(FIG/"Hami-APS-V3.pdf",metadata={"Title":"哈密一期 APS · 八图复核","Subject":NOTE}) as book:
        curves(book)
        curves(book,True)
        compare(book)
        points(book)
        sources(book)
        unwrapped(book)
        timeline(book)
        latency(book)
    print(FIG,flush=True)


if __name__=="__main__":
    make_figures()
