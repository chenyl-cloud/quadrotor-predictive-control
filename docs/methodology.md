# Evaluation methodology

The studies separate model prediction, action selection and the cost of executing a rolling policy. Each study specifies the simulator, available information, candidate actions, scoring rule and independent unit before evaluation.

| Measure | Interpretation |
| --- | --- |
| Terminal position RMSE | Used in the actuation-delay comparison, with trajectories as independent units |
| Mean endpoint Euclidean error | Used in periodic and temporal stochastic wind, with aggregation specified by each study |
| Component position RMSE | Used for spatial-wind prediction trajectories |
| Candidate-cost difference RMSE | At each origin, RMSE over all 36 pairs of nine candidates, relative to the mean candidate costs over 16 conditional scenarios. Average origin-level RMSE across origins, then across the three training seeds for learned methods. |
| Regret | Realized cost of the selected action above the best candidate cost in the same context |
| Closed-loop cost and decision time | Fixed-horizon task cost and measured request time, reported separately |

Train, development and test sets are divided by trajectory or independent environment. Normalization and fitting use training data. Model selection uses development data. Multiple origins, candidates and fixed training seeds within an environment contribute to its estimate. The paired spatial-wind comparisons average seeds within each environment and resample the environment pairs by stratum.

In the cross-simulator wind-tracking study, each simulator contributes its own 48 wind fields. Policies are paired within a field. For the reported cost differences, subtract the right-hand policy from the left-hand policy, so negative values favor the left. Stratified intervals and Holm-adjusted p-values use the comparison families specified for each simulator. [Paired results and designs](../results/wind-tracking/README.md)

Some early prediction evaluations condition on commands recorded from a controller. Independent action-branch and closed-loop experiments answer separate decision questions. Compare results using matching cost definitions, horizons and scenario sets. [Study index](README.md#studies) · [Evaluation scope](limitations.md)

## Tracking time grids

The tracking objective uses 1,000 scored intervals of 10 ms after 100 common prefix intervals. Position and velocity use the right endpoint of each scored interval. Their squared errors are scaled by 0.25 m and 0.5 m/s, with a weight of 0.1 on velocity. The motor term is 0.01 times the mean squared command difference across the four motors, normalized by 5% of hover speed.

- **RotorPy-derived trajectories** record one command in rad/s per interval and include the initial state. The first scored action change is u[100] − u[99].
- **Crazyflow trajectories** record all five native 2 ms endpoints per interval. The motor term uses the first native RPM command in successive 10 ms intervals. The first scored change is u[500] − u[495]. Failure checks use every native endpoint.

The stage cost rate is capped at 100 before time integration. A physical boundary violation fills its entire interval and all subsequent intervals at rate 100, followed by terminal cost 10 and penalty 100. For a completed trajectory the terminal contribution is 0.1 times the final scaled position cost capped at 100. The position RMSE uses the valid portion of the record.

In the wind-tracking controller, the disturbance observer uses the latest completed wind estimate. The forecast uses four completed samples. The optional residual adds a raised-cosine acceleration pulse over ten intervals. Candidate scoring continues through a common 50-interval horizon. The [component implementation](../src/uavpc/control/feedback.py) exposes the two force conventions, autoregression, Crazyflow reference bank, mixer limits and strict-gain selection.
