# Wind tracking under feedback

A fixed-center policy uses the central candidate. A disturbance observer (DOB) supplies feedback compensation. A gated residual controller scores a bounded set of acceleration pulses. The AR(4) and nominal variants use the same residual authority and differ in the wind forecast supplied to scoring.

## Paired results

A negative difference favors the first method. Each simulator has 48 independent test wind fields. The two ensembles have separate pairing and resampling schemes. The RotorPy-derived evaluation contains 1,344 trajectories and the Crazyflow evaluation contains 192 trajectories.

| Simulator and timing | Comparison | Mean cost difference | Stratified 95% interval | Lower / tied / higher |
| --- | --- | ---: | ---: | ---: |
| RotorPy-derived, measured request times | DOB + AR(4) minus fixed center | −0.085563 | [−0.095993, −0.075133] | 48 / 0 / 0 |
| Crazyflow, zero injected delay | DOB + AR(4) minus fixed center | −0.021509 | [−0.027646, −0.015372] | 42 / 0 / 6 |
| RotorPy-derived, paused clock | DOB + AR(4) minus DOB + nominal | −0.006914 | [−0.007953, −0.005874] | 47 / 0 / 1 |
| Crazyflow, zero injected delay | DOB + AR(4) minus DOB + nominal | +0.000686 | [+0.000479, +0.000894] | 13 / 0 / 35 |

For equal control authority in the RotorPy-derived model, the paused-clock comparison is a prespecified secondary contrast. The measured-time contrast of −0.008936 is descriptive. Each primary comparison has its own two-sided test. The seven and three secondary contrasts use separate Holm adjustments.

## Numerical inputs

| Scope | Design | Observations | Contrasts |
| --- | --- | --- | --- |
| RotorPy-derived | [Timing and policy](rotorpy/design.json) | [Field by condition](rotorpy/ROOT_CONDITIONS.csv) | [Statistical results](rotorpy/CONTRASTS.csv) |
| Crazyflow | [Plant and measurement](crazyflow/design.json) | [Paired fields](crazyflow/PAIRED_ROOTS.csv) | [Statistical results](crazyflow/CONTRASTS.csv) |

[Development comparisons](development/) document candidate timing and calibration. [Axis and cost components](crazyflow/DIAGNOSTICS.csv), [interventions](crazyflow/INTERVENTIONS.csv) and [duration strata](crazyflow/TAU_PAIRS.csv) describe behavior after evaluation. Interpret them as exploratory summaries. The [input registry](inputs.sha256.json) binds all numerical inputs used for the bilingual [tables](tables/).

Run the [statistical check](../../scripts/wind_tracking/verify_statistics.py) from the repository root. The [reproduction guide](../../docs/reproduction.md) includes commands for full-resolution plots and the optional Crazyflow trace checks.
