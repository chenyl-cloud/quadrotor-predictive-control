"""Wind-tracking tables. The same cells drive vector tables and UTF-8 CSVs."""
from sources import A0, A1, A2, A3, A4, AR, NOM, LEARN, data, rows
from catalogue import C3, C4, G3, G4, P3, TAU

A3_LABELS = [
    ("AR − fixed", "AR − 固定中心"), ("AR − DOB", "AR − DOB"),
    ("Learned − AR", "学习 − AR"), ("Learned − nominal", "学习 − 名义"),
    ("Learned − random", "学习 − 随机"), ("AR aligned − stale, 100 ms", "AR 前推 − 旧状态，100 ms"),
    ("Learned aligned − stale, 100 ms", "学习前推 − 旧状态，100 ms"),
    ("AR − nominal, paused", "AR − 名义，暂停时钟")]
A4_LABELS = [("AR − fixed", "AR − 固定中心"), ("AR − DOB", "AR − DOB"),
             ("DOB − fixed", "DOB − 固定中心"), ("AR − nominal", "AR − 名义")]
A2_TERMS = [(AR, "fixed"), (AR, "dob"), (AR, "zero_physical_gate__ar4"), (AR, NOM),
            (AR, "dob_always__ar4"), (LEARN, AR), (LEARN, NOM), (LEARN, "dob_gate__random")]
A2_LABELS = [("AR − fixed","AR − 固定中心"),("AR − DOB","AR − DOB"),
             ("AR − physical fallback","AR − 物理回退"),("AR − nominal","AR − 名义"),
             ("AR − always score","AR − 常开"),("Learned − AR","学习 − AR"),
             ("Learned − nominal","学习 − 名义"),("Learned − random","学习 − 随机")]


def signed(value, digits=6):
    return f"{float(value):+.{digits}f}".replace("-", "−")


def interval(low, high):
    return f"[{signed(low)}, {signed(high)}]"


def content(key, lang, posthoc):
    ix = int(lang == "zh")
    def tr(en, zh):
        return (en, zh)[ix]

    comparison = tr("Comparison", "比较")
    diff = tr("Mean ΔJ", "平均 ΔJ")
    wins = tr("W/T/L", "胜/平/负")
    if key == "T01":
        a0 = data(f"{A0}/replay.json")
        a1 = data(f"{A1}/continuation.json")
        a2 = data(f"{A2}/calibration.json")
        a3 = data(G3)
        a4 = data(f"{A4}/sample-size.json")
        return ([tr("Study", "研究设计"), tr("Fields", "风场数"), tr("Observations", "观测量"), tr("Use", "用途")],
                [[tr("Trajectory replay","轨迹复演"),a0["n_replay_fields"],tr(f"{a0['replay']['snapshots']} snapshots",f"{a0['replay']['snapshots']} 个快照"),tr("Implementation","实现核验")],
                 [tr("Action and continuation","动作与接续"),a1["roots"],tr(f"{a1['origins']} shared origins",f"{a1['origins']} 个共同起点"),tr("Development","开发")],
                 [tr("Policy calibration","策略校准"),a2["fixed_fields"],tr(f"{a2['verified_episodes']} episodes",f"{a2['verified_episodes']} 个回合"),tr("Development","开发")],
                 [tr("RotorPy-derived plant","RotorPy 派生实现"),a3["root_count"],tr(f"{a3['unique_episodes']:,} episodes",f"{a3['unique_episodes']:,} 个回合"),tr("Internal test","内部独立验证")],
                 ["Crazyflow",a4["independent_weather"],tr(f"{a4['episodes']} episodes",f"{a4['episodes']} 个回合"),tr("External test","外部独立验证")]],
                [.34,.12,.29,.25])
    if key in ("T02","T03"):
        internal = key == "T02"
        labels = A3_LABELS if internal else A4_LABELS
        cols = (("difference","ci_95_low","ci_95_high","p","equal") if internal else
                ("mean_left_minus_right","ci95_low","ci95_high","p_two_sided","tied"))
        sample = [r for r in rows(C3 if internal else C4) if r[cols[1]]]
        output = []
        for label, row in zip(labels, sample, strict=True):
            counts = "/".join(row[k] for k in ("lower",cols[4],"higher"))
            output.append([label[ix], signed(row[cols[0]]), interval(row[cols[1]],row[cols[2]]),
                           f"{float(row['p_Holm'] or row[cols[3]]):.6f}", counts])
        return [comparison,diff,tr("95% interval","95% 区间"),tr("p*","p*"),wins],output,[.31,.14,.305,.13,.115]
    if key == "T04":
        path = data(G4)["a3_timing_path"]
        output = []
        for name, value, frac in [
            (tr("Both policies at 50 ms","两种策略均取 50 ms"),"equal_50ms_difference","equal_delay_fraction"),
            (tr("AR at 50 ms vs measured","AR 取 50 ms 对实测调度"),"ar4_50ms_minus_measured","timing_fraction"),
            (tr("Measured policy gap","两种策略的实测差"),"measured_learned_minus_ar4",None)]:
            output.append([name, signed(path[value],9), f"{100*path[frac]:.2f}%" if frac else "100.00%"])
        return [tr("Path segment","比较路径"),diff,tr("Fraction of gap","占实测差比例")],output,[.49,.27,.24]
    if key == "T05":
        paired = {(r["comparison"],r["tau_s"]):r for r in rows(TAU)}
        output = []
        for name, label in zip(("primary","AR4_vs_DOB","DOB_vs_fixed","AR4_vs_nominal"),A4_LABELS,strict=True):
            cells = [label[ix]]
            for tau in ("0.25","0.5"):
                r = paired[name,tau]
                cells.extend([signed(r["mean_left_minus_right"]),f"{r['lower']}/{r['roots']}"])
            output.append(cells)
        return [comparison,"ΔJ, 0.25 s",tr("Wins","胜场"),"ΔJ, 0.50 s",tr("Wins","胜场")],output,[.32,.22,.12,.22,.12]
    if key == "T06":
        contrasts = data(f"{A2}/policy-comparisons.json")["comparisons"]
        output = []
        for pair, label in zip(A2_TERMS,A2_LABELS,strict=True):
            r = contrasts[" - ".join(pair)]
            output.append([label[ix],signed(r["mean_left_minus_right"]),interval(*r["descriptive_root_bootstrap_95"]),
                           "/".join(str(r[k]) for k in ("wins","ties","losses"))])
        return [comparison,diff,tr("Descriptive 95% interval","描述性 95% 区间"),wins],output,[.31,.18,.36,.15]
    if key == "T07":
        p = {(r["condition"],int(r["horizon_steps"])):r for r in rows(P3) if r["target"]=="wind_x"}
        learned = data(G3)["prediction"]["measured/"+LEARN]
        output = []
        for h in (10,20,50):
            rmse = [f"{float(p['measured/'+m,h]['pooled_RMSE']):.3f}" for m in (AR,LEARN,NOM)]
            stat = learned[str(h)]["wind_x"]
            output.append([f"{h*10}",*rmse,f"{100*stat['coverage']:.2f}%",f"{stat['width']:.3f}",stat["available"]])
        return [tr("Horizon (ms)","时域 (ms)"),"AR",tr("Learned","学习"),tr("Nominal","名义"),
                tr("Coverage","覆盖率"),tr("Width","宽度"),tr("Windows","窗口数")],output,[.18,.12,.14,.14,.16,.12,.14]
    if key == "T08":
        output = []
        for root, r in posthoc["higher_total_roots"].items():
            d = r["difference"]
            output.append([root,*[signed(d[k]) for k in ("J_total","J_pos_x","J_pos_z","J_act")],
                           f"{100*r['boundary_fraction_of_action_increment']:.1f}%"])
        return [tr("Wind field","风场"),"ΔJ","ΔJpos,x","ΔJpos,z","ΔJact",tr("Block share","块首占比")],output,[.19,.16,.16,.16,.16,.17]
    raise ValueError(key)
