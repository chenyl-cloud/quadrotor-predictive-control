# 四旋翼飞行器预测控制

[English](README.md) · [研究索引](docs/README.md) · [复算指南](docs/reproduction.md) · [数据说明](data/README.md) · [模型说明](models/README.md) · [引用信息](CITATION.cff)

**预测更准确，四旋翼就能更好地跟踪目标轨迹吗？** 本项目在仿真环境中研究执行延迟、电机参数不确定性和风扰动如何影响状态预测、候选动作排序与闭环跟踪。第二项研究进一步考察，在已有反馈控制和扰动观测器的条件下，风速预报能带来多大增益。

## 直接复算

在仓库根目录执行下列命令。示例仅使用 Python 3.10 及以上版本的标准库和仓库内的配对数据。

~~~bash
python3 examples/compare_predictions.py
~~~

~~~text
Spatial test I   relative cost vs nominal   +0.6849%
Spatial test II   relative cost vs nominal   +0.5373%
~~~

正号表示相对代价模型选出的动作产生了较高的平均跟踪代价。程序按风场配对，先分别计算两种控制方法的平均代价，再计算相对变化。[统计方法](docs/methodology.md)

## 主要结果

### 预测精度与控制效果

在时变随机风下，四阶自回归模型将 0.5 秒预测终点的平均位置误差从 15.224 毫米降至 9.688 毫米。三种方法中，零风名义物理模型的 10 秒闭环平均代价最低。预测评估包含 80 个独立测试环境，闭环评估覆盖 24 个配对环境。

| 预测方法 | 平均终点误差（毫米）↓ | 平均闭环代价 ↓ |
| --- | ---: | ---: |
| 零风名义物理模型 | 15.224 | 0.14216 |
| 四阶自回归模型 AR(4) | 9.688 | 0.14446 |
| 瞬时混合多层感知机 | 9.846 | 0.16003 |

在两组空间随机风测试中，相对代价策略的平均代价分别比名义物理基线高 **0.6849%**（36 个风场，95% 区间为 0.2718% 至 1.0803%）和 **0.5373%**（48 个风场，95% 区间为 0.2949% 至 0.7927%）。同一风场内的多个训练种子先取平均，每个独立风场提供一组配对观测。

[时变随机风](docs/studies/phase05/README.md) · [空间随机风测试一](docs/studies/phase06/README.md) · [空间随机风测试二](docs/studies/phase07/README.md)

![空间风场测试的九个候选控制序列、两条评分路径和滚动时域](docs/assets/control-architecture.png)

*空间风场测试中的滚动决策。控制器在九个候选动作中选择一项，执行前 0.1 秒的指令后，结合最新状态重新规划。*

### 反馈控制下的风扰动跟踪

在两套仿真系统中，扰动观测器（DOB）与 AR(4) 评分相结合的控制策略，相较固定中心策略均降低了平均代价。进一步固定残差动作的可用幅度，用零风预报作为对照，AR(4) 带来的增量差异随仿真系统和计时条件而变化。

| 配对平均代价差，左侧方法减右侧方法 | 基于 RotorPy 的模型 | Crazyflow |
| --- | ---: | ---: |
| DOB + AR(4) 与固定中心策略 | −0.085563，实测耗时 | −0.021509，零注入延迟 |
| DOB + AR(4) 与 DOB + 零风评分 | −0.006914，暂停仿真时钟 | +0.000686，零注入延迟 |

两套仿真系统各用 48 个独立风场，分别在系统内部配对。负值表示左侧方法代价较低。[统计区间与配对数据](results/wind-tracking/README.md)

## 安装与核验

建议在 Linux 的独立 Python 环境下运行。以下命令依次检查悬停数值、复算一个已保存样本并核验 12 项配对比较。重复运行时请为输出指定新路径。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_release.py tests/test_feedback.py
uavpc demo --output scratch/hover.npz
uavpc reproduce --sample data/samples/p5_prediction.npz --output scratch/score.json
python scripts/wind_tracking/verify_statistics.py
~~~

[复算指南](docs/reproduction.md) 说明模型推理、图表重绘与可选数据下载方法。基础测试只需仓库内置样本。

### 逐条复算闭环代价

[轨迹复算程序](scripts/verify_trajectories.py) 可从五个数据包的 **3,072 条去重轨迹**计算固定时域代价，保留计时研究中 344 条提前终止记录。程序还会核对 Crazyflow 的三轴跟踪误差、电机指令差分和依据已保存决策重建的控制目标。[命令与误差容限](docs/reproduction.md#trajectory-verification)

## 仓库导航

| 目录 | 内容 |
| --- | --- |
| [src/uavpc](src/uavpc/) | 动力学、预测模型、风速估计、候选评价及数据工具 |
| [reference](reference/README.md) | 控制器实现选段和仿真器补丁 |
| [configs](configs/) | 模型参数、评估条件及数据划分 |
| [results](results/) | 实测结果、配对差异及分项诊断 |
| [artifacts](artifacts/manifest.json) | 版本化附件、字节数与文件校验清单 |
| [scripts](scripts/) | 作图、统计复算及一致性校验工具 |
| [tests](tests/) | 数值回归与数据完整性测试 |

发行内容支持基于已保存数据的数值复算及部分模型推理。[适用范围](docs/limitations.md) 进一步说明仿真假设、超时结果与各实现的复现条件。

## 引用与许可

请引用[软件版本](CITATION.cff)，并记录使用的数据包标识及 SHA-256 摘要。原创代码采用 [MIT 许可](LICENSE)，仿真数据和数值结果适用[数据许可](data/LICENSE)。[第三方声明](THIRD_PARTY_NOTICES.md) 列出仿真平台及其版本。

[参与贡献](CONTRIBUTING.md) · [安全问题](SECURITY.md) · [版本记录](CHANGELOG.md)
