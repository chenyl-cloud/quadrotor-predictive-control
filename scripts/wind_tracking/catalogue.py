"""Bilingual captions and the frozen input paths behind each publication asset."""
from sources import A0, A1, A2, A3, A4, PREP, V12, DEV12

C3 = f"{A3}/CONTRASTS.csv"
C4 = f"{A4}/CONTRASTS.csv"
D4 = f"{A4}/DIAGNOSTICS.csv"
G3 = f"{A3}/prediction-summary.json"
G4 = f"{A3}/timing-decomposition.json"
P3 = f"{A3}/PREDICTION.csv"
CND = f"{A3}/CONDITIONS.json"
REC1 = f"{A1}/continuation.json"
TAU = f"{A4}/TAU_PAIRS.csv"
BANK = f"{A4}/INTERVENTIONS.csv"
DESCR = "Crazyflow nominal decisions and six higher-cost root pairs"

# ID, English and Chinese captions, source names, optional post hoc trace group.
ITEMS = {
    "F01": ("Action value under two continuations. Left: true gain over the center for the first action selected by the open-tail hindsight oracle, rescored with either tail. Right: origins with positive hindsight gain when selection is repeated under each tail. The same 36 origins come from 12 development wind fields.",
            "两种接续下的动作价值。左图为按开环尾段事后选定的同一首段在两种尾段下相对中心的真实收益。右图为各尾段分别重新选优后具有正收益的起点数。12 个开发风场共用 36 个起点。", [REC1], False),
    "F02": ("Measured-clock paired costs on the 48 independent RotorPy-derived wind fields. Markers are means and horizontal intervals are pointwise stratified 95% intervals. The two panels use different horizontal scales. Each method incurs its measured execution timing.",
            "RotorPy 派生实现的 48 个独立风场。点为实测时钟下的配对均差，线为逐项分层 95% 区间。两个面板横轴刻度不同，各方法按自身实测耗时执行。", [C3], False),
    "F03": ("Controlled delivery delays in the RotorPy-derived simulator. Counts refer to 48 episodes per scoring method and delay. Both state-forward policies complete every episode. The right panel shows their mean total cost. The shared zero-delay cases are counted once in the experiment.",
            "RotorPy 派生实现中的受控派发延迟。每种评分方法、每档延迟各 48 个回合，两组前推对齐策略均完成全程。右图为前推组平均总成本。零延迟使用共同回合。", [CND], False),
    "F04": ("Closed-loop cost differences in two independent simulators, with pointwise stratified 95% intervals. In the RotorPy-derived simulator the first two comparisons use the measured clock and the forecast comparison uses the paused clock. Crazyflow uses zero injected delay throughout. Wind fields are paired within each panel.",
            "两个独立仿真实现内的配对成本差及逐项分层 95% 区间。RotorPy 派生实现的前两项使用实测时钟，预测增量使用暂停时钟。Crazyflow 四组均采用零附加派发延迟。各面板分别按风场配对。", [C3,C4], False),
    "F05": ("Horizontal tracking and total cost in Crazyflow. Each point is one AR(4)-versus-fixed wind-field pair. Filled triangles mark the six cases with increased total cost. The bars show mean component differences over all 48 fields. A positive difference raises total cost.",
            "Crazyflow 横向跟踪与总成本。每个点为一个风场内 AR(4) 组合与固定中心的配对差。三角形标出总成本上升的六根。条形为全部 48 根的分项均差，正值增加总成本。", [D4], False),
    "F06": ("Post hoc diagnostics in Crazyflow. Left: AR(4) minus nominal total cost for 24 wind fields at each time scale, with the mean marked by a dash. Right: mean signed nominal pulse within bins of the last negative public wind estimate, including zero choices. Bin occupancy is available in the data table accompanying the figure.",
            "Crazyflow 事后诊断。左图为每档 24 根的 AR(4) 减名义评分总成本，中间横线为均值。右图按最近一次公开风估计的负值分箱，给出含零选择的名义有符号脉冲均值。各箱计数随图提供。", [D4,TAU,BANK,f"{A4}/PAIRED_ROOTS.csv",f"{PREP}/design.json",], True),
    "F07": ("Development timing and startup calibration. Left: median latency over 126 paired calls per method before and after the CPU optimization. Right: paired 10 s cost change for six methods after the startup-budget update, at identical per-request runtimes on 12 development wind fields.",
            "开发期计时与启动校准。左图为各方法 126 对请求在 CPU 优化前后的耗时中位数。右图在 12 个开发根上复用逐请求耗时，比较更新启动预算前后六种方法的十秒成本。", [f"{A0}/replay.json",f"{DEV12}/timing.json"], False),
    "F08": ("Forecast quality and input sensitivity on measured trajectories. Left: realized local wind RMSE at three horizons. Right: tenth-bin analytic-mean wind RMSE for the frozen learned model at matched locations under input substitutions. These two panels use different prediction estimands.",
            "实测轨迹上的预测误差与输入敏感性。左图为三个时域的局部风 RMSE，右图为冻结学习模型在配对位置替换输入时，第十个风区间解析均值的 RMSE。两图使用不同的预测统计量。", [P3,G3], False),
    "T01": ("Experimental units and independent samples. Development fields recur across development stages. A3 and A4 use separate wind draws. Each root contributes one paired difference to a formal contrast.",
            "实验单位与独立样本。开发阶段复用开发环境。两次独立实验分别生成风场，每个风场对每项正式比较贡献一个配对差。",
            [f"{A0}/replay.json",REC1,f"{A2}/calibration.json",G3,f"{A4}/sample-size.json"],False),
    "T02": ("All eight preregistered RotorPy-derived comparisons. AR denotes the DOB-anchored AR(4) policy. Costs are left minus right. Pointwise stratified intervals, primary raw two-sided p and seven-test Holm p for secondaries. W/T/L counts refer to the left role at root level. The two delay contrasts include locked failure costs.",
            "RotorPy 派生实现八项预注册比较。AR 表示 DOB 锚定的 AR(4) 组合。成本差为左减右，报告逐项分层区间、主项原始双侧 p 及七项次要比较的 Holm p。胜／平／负按左组计。两项延迟对照含冻结失败计分。",[C3],False),
    "T03": ("All four preregistered Crazyflow contrasts. AR denotes the DOB-anchored AR(4) policy. Costs are left minus right. The primary uses the raw two-sided p and secondary comparisons form one Holm family of three. Positive AR(4) minus nominal favors nominal scoring.",
            "Crazyflow 四项预注册比较。AR 表示 DOB 锚定的 AR(4) 组合。成本差为左减右，主项取原始双侧 p，三项次要比较组成一个 Holm 家族。AR(4) 减名义评分为正时，名义策略成本较低。",[C4],False),
    "T04": ("Arithmetic decomposition along a specified timing path in the RotorPy-derived simulator. The learned measured-clock cost equals its aligned 50 ms cost in all 48 fields. Percentages use the measured learned-minus-AR(4) gap as denominator.",
            "RotorPy 派生实现的指定时序路径分解。学习策略的实测成本与其前推对齐 50 ms 成本在 48 根上一致。分母为实测学习减实测 AR(4) 的均差。",[G4,f"{A3}/ROOT_CONDITIONS.csv"],False),
    "T05": ("Crazyflow paired mean costs by wind time scale. Each stratum displayed here pools 24 fields across the registered spatial geometries. Counts indicate lower total cost for the left role. Both time-scale columns are descriptive.",
            "Crazyflow 两档风扰时间尺度的配对成本均差，每档汇集各预注册空间几何的 24 个风场。根数为左组成本较低的数量。两列均为描述性统计。",[TAU],False),
    "T06": ("Development comparisons for DOB-anchored policies. Each paired mean and descriptive 95% interval uses 12 development fields. Intervals come from the archived whole-root resampling. The last three comparisons use frozen seed 7101.",
            "DOB 锚定策略的开发对照。每项均差及描述性 95% 区间来自 12 个开发风场的整根重抽。最后三项采用种子 7101 的冻结模型。",[f"{A2}/policy-comparisons.json"],False),
    "T07": ("Measured-clock wind forecasts. RMSE uses the realized local x wind along each method's own trajectory. Learned 90% coverage is empirical and its width is in m/s. The sample column counts valid windows for each scoring method.",
            "实测时钟下的风预测。RMSE 沿各自轨迹以局部 x 风为真值。学习模型的名义 90% 区间报告经验覆盖率与宽度（m/s）。样本数为每种方法的有效窗口数。",[P3,G3],False),
    "T08": ("Six Crazyflow fields where AR(4) increases total cost relative to fixed. Differences use the same ten-second horizon. The boundary share divides the increment in block-start action cost by the increment in all action cost. The full per-root ledger includes y, velocity and terminal terms.",
            "Crazyflow 中 AR(4) 相对固定中心总成本升高的六个风场。全部差值来自同一十秒窗口。块首占比以块首动作成本增量除以动作总成本增量。完整逐根账本另含 y、速度与终端项。",[D4],True),
}
