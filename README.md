# Quadrotor Predictive Control

[简体中文](README.zh-CN.md) · [Study guide](docs/README.md) · [Reproduce the results](docs/reproduction.md) · [Data](data/README.md) · [Models](models/README.md) · [Citation](CITATION.cff)

**When does a better prediction improve a quadrotor's trajectory?** This repository examines how actuation delay, motor uncertainty and wind affect the link between forecasting, ranking candidate actions and tracking a reference in simulation. A second study isolates the incremental value of a wind forecast alongside feedback and a disturbance observer.

## Run a comparison

From the repository root, recover two spatial-wind comparisons from the paired cost tables. Python 3.10 or later suffices. The example uses the standard library and the bundled CSV files.

~~~bash
python3 examples/compare_predictions.py
~~~

~~~text
Spatial test I   relative cost vs nominal   +0.6849%
Spatial test II   relative cost vs nominal   +0.5373%
~~~

A positive change means the learned relative-cost policy incurred a higher mean tracking cost than nominal physics. The script pairs methods by wind field and computes the ratio of means. [Derivation and uncertainty](docs/methodology.md)

## Findings

### Prediction and decision quality

In temporal stochastic wind, a fourth-order autoregressive predictor reduced mean endpoint error at 0.5 s from 15.224 to 9.688 mm. The nominal model had the lowest mean ten-second cost among the three methods below. The offline estimates use 80 test environments. Closed-loop costs use 24 paired environments.

| Predictor | Mean endpoint error (mm) ↓ | Mean tracking cost ↓ |
| --- | ---: | ---: |
| Nominal zero-wind physics | 15.224 | 0.14216 |
| Autoregressive, AR(4) | 9.688 | 0.14446 |
| Instantaneous hybrid MLP | 9.846 | 0.16003 |

Across two spatial-wind tests, the paired relative cost increases were **0.6849%** (95% interval 0.2718% to 1.0803%, 36 fields) and **0.5373%** (0.2949% to 0.7927%, 48 fields). Each field contributes one paired observation after averaging the applicable training seeds.

[Temporal wind](docs/studies/phase05/README.md) · [Spatial test I](docs/studies/phase06/README.md) · [Spatial test II](docs/studies/phase07/README.md)

![Mean ten-second costs for three hybrid-model seeds, the AR predictor and the nominal predictor, with paired error bars for the hybrid versus AR comparison](results/phase05/figures/control_cost_and_intervals.png)

*Temporal wind. Left, each learned seed and the two reference policies. Right, the three-seed mean cost minus AR(4), with exploratory subsets of six environments each.*

### Wind tracking with feedback

Adding an AR(4)-scored residual to a disturbance observer (DOB) lowered average cost relative to a fixed-center controller in both simulators. Replacing the AR(4) forecast with zero wind at **equal control authority** isolates a smaller contrast whose sign depends on the simulator and timing condition.

| Comparison, left minus right | RotorPy-derived model | Crazyflow |
| --- | ---: | ---: |
| DOB + AR(4) vs. fixed center | −0.085563, measured timing | −0.021509, zero injected delay |
| DOB + AR(4) vs. DOB + nominal | −0.006914, paused clock | +0.000686, zero injected delay |

Each column uses a separate set of 48 independent wind fields. Negative values favor the left policy. Costs are compared within each simulator. [Design, intervals and paired data](results/wind-tracking/README.md)

## Install and verify

Use a fresh Python environment on Linux. These commands run a hover check, rescore an archived sample and verify 12 statistical contrasts. Give each run a fresh output path.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_release.py tests/test_feedback.py
uavpc demo --output scratch/hover.npz
uavpc reproduce --sample data/samples/p5_prediction.npz --output scratch/score.json
python scripts/wind_tracking/verify_statistics.py
~~~

The [reproduction guide](docs/reproduction.md) covers model inference, figure generation and optional downloads. The core checks run from a source checkout without downloading any large bundles.

### Check the individual trajectories

The [trajectory verifier](scripts/verify_trajectories.py) reconstructs fixed-horizon costs from **3,072 distinct records** across five bundles, including 344 early terminations in the timing study. It also checks the Crazyflow tracking errors, motor-command differences and issued targets against the recorded decisions. [Commands and tolerances](docs/reproduction.md#trajectory-verification)

## Repository map

| Location | Contents |
| --- | --- |
| [src/uavpc](src/uavpc/) | Dynamics, prediction models, wind estimation, candidate evaluation and data utilities |
| [reference](reference/README.md) | Selected controller implementations and simulator patches |
| [configs](configs/) | Model, evaluation and split parameters |
| [results](results/) | Measured outcomes, paired comparisons and wind-tracking diagnostics |
| [artifacts](artifacts/manifest.json) | Versioned bundles, byte counts and per-file checksum indexes |
| [scripts](scripts/) | Figure generation, statistics and consistency checks |
| [tests](tests/) | Numerical and data-integrity regressions |

The release supports numerical reproduction from saved measurements and selected inference paths. [Evaluation boundaries](docs/limitations.md) describe the simulator assumptions, timing failures and coverage of the available implementations.

## Citation and reuse

Cite the [software version](CITATION.cff) and record the identifiers and SHA-256 digests of the bundles used. Original software is available under [MIT](LICENSE). The [data license](data/LICENSE) covers simulation data and numerical results. [Third-party notices](THIRD_PARTY_NOTICES.md) identify the simulators and revisions.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Version history](CHANGELOG.md)
