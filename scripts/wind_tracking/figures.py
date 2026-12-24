"""Draw the eight scientific figures. Each function reads frozen data through sources.py."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from sources import A0, A3, A4, AR, NOM, LEARN, PREP, DEV12, data, rows
from catalogue import REC1, C3, C4, D4, CND, TAU, P3, G3
from diagnostics import signed_nominal

BLUE, ORANGE, TEAL, INK, GRAY = "#0072B2", "#BC4B00", "#007C64", "#20313C", "#536777"


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.62), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.065, h_pad=0.06, wspace=0.075)
    return fig, axes


def title(ax, letter, text):
    ax.set_title(f"({letter})  {text}", loc="left", pad=7, fontweight="bold", fontsize=9)


def zero(ax, vertical=False):
    if vertical:
        ax.axvline(0, color=GRAY, linewidth=.75, zorder=0)
    else:
        ax.axhline(0, color=GRAY, linewidth=.75, zorder=0)


def forest(ax, package, fields, labels, tr, color=BLUE):
    value, lo, hi = fields
    y = np.arange(len(package))
    for i, row in enumerate(package):
        m, l, h = (1000*float(row[k]) for k in fields)
        ax.plot([l,h],[i,i],color=color,lw=1.9,solid_capstyle="round")
        ax.scatter(m,i,color=color,marker="o",s=26,zorder=3,edgecolor="white",linewidth=.45)
    zero(ax, True)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(package)-.5, -.5)
    ax.set_xlabel(tr("Paired cost difference (×10⁻³)", "配对成本差 (×10⁻³)"))
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.grid(axis="x")


def f01(tr):
    summary = data(REC1)["summary"]
    names = ("motor_pulse","outer_x")
    fig, (left, right) = panels()
    x = np.arange(2)
    groups = [tr("Motor pulse","电机脉冲"), tr("Outer loop","外环前馈")]
    for dx, tail, label, color in ((-.18,"open",tr("Open","开环"),BLUE),(.18,"feedback",tr("Feedback","反馈"),ORANGE)):
        gains = [(summary[k]["tails"]["open"]["Oracle"]["mean_gain"]["total"] if tail=="open" else
                  summary[k]["open_to_feedback_mean_gain"]["Oracle"])*1e6 for k in names]
        counts = [summary[k]["tails"][tail]["Oracle"]["improve"] for k in names]
        left.bar(x+dx,gains,width=.32,color=color,label=label)
        bars=right.bar(x+dx,counts,width=.32,color=color)
        right.bar_label(bars,padding=2,fontsize=8)
    title(left,"a",tr("Same first action","沿用同一首段"))
    title(right,"b",tr("Reselect under each tail","按各自尾段重新选优"))
    left.legend(frameon=False,loc="upper left")
    left.set_ylabel(tr("True cost saving (×10⁻⁶)","真实成本节省 (×10⁻⁶)"))
    right.set_ylabel(tr("Origins with a gain (of 36)","获益起点数（共 36 个）"))
    right.set_ylim(0,41)
    right.set_yticks([0,12,24,36])
    for ax in (left,right):
        ax.set_xticks(x,groups)
        ax.grid(axis="y")
    zero(left)
    return fig


def f02(tr):
    r = rows(C3)
    fig,(a,b) = panels()
    idx = ("difference","ci_95_low","ci_95_high")
    title(a,"a",tr("AR(4) policy","AR(4) 组合策略"))
    title(b,"b",tr("Frozen learned policy","冻结学习策略"))
    forest(a,r[:2],idx,[tr("vs fixed","对固定中心"),tr("vs DOB","对 DOB")],tr)
    forest(b,r[2:5],idx,[tr("vs AR(4)","对 AR(4)"),
                          tr("vs nominal","对名义评分"),tr("vs random","对随机介入")],tr,TEAL)
    return fig


def f03(tr):
    r = data(CND)
    fig,(a,b) = panels()
    delay = [0,10,20,50,100]
    for method,label,color,marker in ((AR,"AR(4)",BLUE,"o"),(LEARN,tr("Learned","学习"),ORANGE,"s")):
        stale=[r[("paused/" if d==0 else f"d{d//10}/stale/")+method] for d in delay]
        aligned=[r[("paused/" if d==0 else f"d{d//10}/aligned/")+method] for d in delay]
        a.plot(delay,[sum(c["failure_counts"].values()) for c in stale],marker=marker,
               color=color,label=label,fillstyle="none" if method==LEARN else "full",ls="--" if method==LEARN else "-")
        b.plot(delay,[c["mean_cost"] for c in aligned],marker=marker,color=color,ls="--" if method==LEARN else "-")
    a.set_ylim(-2,52)
    a.set_yticks([0,12,24,36,48])
    a.set_ylabel(tr("Episodes with a boundary failure","触发物理边界的回合数"))
    b.set_ylabel(tr("Mean 10 s cost","十秒平均成本"))
    a.legend(frameon=False,loc="lower right")
    title(a,"a",tr("Stale-state delivery","旧状态派发"))
    title(b,"b",tr("State-forward alignment","生效状态前推对齐"))
    for ax in (a,b):
        ax.set_xlabel(tr("Delivery delay (ms)","派发延迟 (ms)"))
        ax.set_xticks(delay)
        ax.grid(axis="y")
    return fig


def f04(tr):
    f3,f4=rows(C3),rows(C4)
    labels=[tr("AR − fixed","AR − 固定"),"AR − DOB",tr("AR − nominal","AR − 名义")]
    fig,(a,b)=panels()
    title(a,"a",tr("RotorPy-derived","RotorPy 派生实现"))
    title(b,"b","Crazyflow")
    forest(a,[f3[i] for i in (0,1,7)],("difference","ci_95_low","ci_95_high"),labels,tr)
    forest(b,[f4[i] for i in (0,1,3)],("mean_left_minus_right","ci95_low","ci95_high"),labels,tr,ORANGE)
    return fig


def f05(tr):
    records={(r["root"],r["role"]):r for r in rows(D4)}
    roots=sorted({root for root,role in records})
    def delta(term):
        return np.array([float(records[i,AR][term])-float(records[i,"fixed"][term]) for i in roots])*1000
    x,y=delta("J_pos_x"),delta("J_total")
    fig,(a,b)=panels()
    for mask,color,mark,label in ((y<0,BLUE,"o",tr("Total decreases","总成本降低")),
                                  (y>0,ORANGE,"^",tr("Total increases","总成本升高"))):
        a.scatter(x[mask],y[mask],s=18,alpha=.85,color=color,marker=mark,label=label)
    zero(a)
    a.set_xlabel(tr("x-position cost difference (×10⁻³)","x 向位置成本差 (×10⁻³)"))
    a.set_ylabel(tr("Total cost difference (×10⁻³)","总成本差 (×10⁻³)"))
    a.legend(frameon=False,loc="lower right",fontsize=7)
    values=[delta(k).mean() for k in ("J_pos_x","J_pos_y","J_pos_z","J_vel","J_act","J_terminal")]
    labels=[tr("x position","x 位置"),tr("y position","y 位置"),tr("z position","z 位置"),
            tr("Velocity","速度"),tr("Action","动作"),tr("Terminal","终端")]
    b.barh(np.arange(6),values,height=.55,color=[TEAL if v<0 else ORANGE for v in values])
    b.set_yticks(np.arange(6),labels)
    b.invert_yaxis()
    zero(b,True)
    b.grid(axis="x")
    b.set_xlabel(tr("Mean cost difference (×10⁻³)","成本分项均差 (×10⁻³)"))
    title(a,"a",tr("48 wind-field pairs","48 个配对风场"))
    title(b,"b",tr("AR(4) policy minus fixed","AR(4) 组合减固定中心"))
    return fig


def tau_pulse_bins():
    means = {}
    levels=np.array(data(f"{PREP}/design.json")["policy"]["candidate_acceleration_levels_m_s2"])
    for tau in (.25,.5):
        records=[r for r in rows(D4) if r["role"]==NOM and float(r["target_tau"])==tau]
        winds,amps=zip(*(signed_nominal(r["root"],levels) for r in records))
        w,a=np.concatenate(winds),np.concatenate(amps)
        # Fixed bins of width 0.5 m/s. Include sparsely occupied bins in the CSV.
        bucket=np.floor(w/.5).astype(int)
        points=[]
        for k in sorted(set(bucket)):
            mask=bucket==k
            points.append(dict(tau=tau,left=k*.5,right=(k+1)*.5,n=int(mask.sum()),
                               mean_negative_wind=float(w[mask].mean()),mean_pulse=float(a[mask].mean())))
        assert sum(item["n"] for item in points)==2400
        means[tau]=points
    return means


def f06(tr, bins):
    fig,(a,b)=panels()
    paired=rows(f"{A4}/PAIRED_ROOTS.csv")
    for i,(tau,color,mark) in enumerate(((.25,BLUE,"o"),(.5,ORANGE,"s"))):
        values=sorted(1000*float(r["left_minus_right"]) for r in paired
                      if r["comparison"]=="AR4_vs_nominal" and float(r["tau_s"])==tau)
        offsets=np.tile([-.09, .05, -.03, .1],6)
        a.scatter(i+offsets,values,s=12,alpha=.67,color=color,marker=mark)
        a.plot([i-.21,i+.21],[np.mean(values)]*2,color=INK,lw=2.2)
        retained=[r for r in bins[tau] if r["n"]>=10]
        b.plot([r["mean_negative_wind"] for r in retained],[r["mean_pulse"] for r in retained],
               color=color,marker=mark,label=f"{tau:.2f} s",ls="-" if i==0 else "--")
    zero(a)
    zero(b)
    a.set_xlim(-.45,1.45)
    a.set_xticks([0,1],["0.25","0.50"])
    a.set_xlabel(tr("Wind time scale (s)","风扰时间尺度 (s)"))
    a.set_ylabel(tr("AR − nominal, ΔJ (×10⁻³)","AR 减名义，ΔJ (×10⁻³)"))
    b.set_xlabel(tr("Negative last wind estimate (m/s)","最近风估计的负值 (m/s)"))
    b.set_ylabel(tr("Signed pulse (m/s²)","有符号脉冲幅值 (m/s²)"))
    b.legend(frameon=False)
    b.yaxis.set_major_locator(MaxNLocator(5))
    title(a,"a",tr("Within-field differences","风场内配对差"))
    title(b,"b",tr("Nominal policy · bins with n ≥ 10","名义策略 · 每箱至少 10 次"))
    return fig


def f07(tr):
    timing=data(f"{A0}/replay.json")["timing"]
    matched=data(f"{DEV12}/timing.json")["matched_minus_old"]
    fig,(a,b)=panels()
    for i,(key,label,color) in enumerate((("fixed_center",tr("Fixed","固定中心"),GRAY),("nominal",tr("Nominal","名义"),TEAL),
                                         ("relative_extended",tr("Learned","学习"),ORANGE))):
        a.plot([0,1],[timing[key][k]["p50"] for k in ("baseline_end_to_end","optimized_end_to_end")],
               color=color,marker=("o","s","^")[i],label=label)
    a.set_xlim(-.25,1.25)
    a.set_ylim(25,85)
    a.set_xticks([0,1],[tr("Original","原实现"),tr("Optimized","优化后")])
    a.set_ylabel(tr("Median request time (ms)","请求耗时中位数 (ms)"))
    a.legend(frameon=False,fontsize=7,ncol=3,loc="upper center",handlelength=1)
    keys=("fixed","dob",NOM,AR,LEARN,"dob_gate__random")
    values=[1000*matched[k]["mean_new_minus_old"] for k in keys]
    b.scatter(values,np.arange(6),color=BLUE,s=24)
    b.set_yticks(np.arange(6),[tr("Fixed","固定中心"),"DOB",tr("Nominal","名义"),"AR(4)",tr("Learned","学习"),tr("Random","随机")])
    b.invert_yaxis()
    b.set_xlabel(tr("New minus old cost (×10⁻³)","新预算减旧预算成本 (×10⁻³)"))
    b.grid(axis="x")
    zero(b,True)
    title(a,"a",tr("Replay timing","复演计时"))
    title(b,"b",tr("Matched computation times","逐请求同耗时配对"))
    return fig


def f08(tr):
    r=rows(P3)
    fig,(a,b)=panels()
    for key,label,color,mark in ((AR,"AR(4)",BLUE,"o"),(LEARN,tr("Learned","学习"),ORANGE,"s"),(NOM,tr("Nominal","名义"),GRAY,"^")):
        points=sorted((float(x["horizon_steps"])/100,float(x["pooled_RMSE"])) for x in r
                      if x["condition"]=="measured/"+key and x["target"]=="wind_x")
        h,v=zip(*points)
        a.plot(h,v,marker=mark,label=label,color=color)
    a.set_xlabel(tr("Forecast horizon (s)","预测时域 (s)"))
    a.set_ylabel(tr("Wind RMSE (m/s)","风速 RMSE (m/s)"))
    a.set_xticks([.1,.2,.5])
    a.set_ylim(.41,.78)
    a.legend(frameon=False,fontsize=7,loc="lower right",handlelength=1.1)
    variants=data(G3)["sensitivity"]["measured"]["variants"]
    keys=("original","history_only","current_only","joint","fixed_same_location")
    b.scatter([variants[k]["tenth_rmse"] for k in keys],np.arange(len(keys)),s=27,color=TEAL)
    b.set_yticks(np.arange(len(keys)),[tr("Original","原输入"),tr("History only","仅换历史"),tr("State only","仅换状态"),
                                     tr("Joint","联合替换"),tr("Full fixed input","完整固定中心输入")])
    b.invert_yaxis()
    b.grid(axis="x")
    b.set_xlabel(tr("Wind RMSE (m/s)","风速 RMSE (m/s)"))
    b.xaxis.set_major_locator(MaxNLocator(4))
    title(a,"a",tr("Realized local wind","实际轨迹局部风"))
    title(b,"b",tr("Matched-position substitutions","同位置输入替换"))
    return fig


def write_csv(path, headers, records):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(records)
