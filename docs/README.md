# Study guide

The central question is how model errors propagate through a decision. A forecast is evaluated on future states, a scorer ranks candidate actions, and a closed-loop policy repeatedly acts on the state it reaches. The three comparisons have different sampling units and objectives.

## Studies

| Study | Question | Numerical record |
| --- | --- | --- |
| [Actuation delay](studies/phase01/README.md) | How well does a known queue explain delayed actuation? | [Delay measurements](../results/phase01/confirmation_summary.json) |
| [Motor dynamics](studies/phase02/README.md) | How does causal identification affect tracking reliability? | [Reliability counts](../results/phase02/confirmation_summary.json) |
| [Parameter uncertainty](studies/phase03/README.md) | How does an admissible set affect decision regret? | [Regret](../results/phase03/study_summary.json) |
| [Periodic wind](studies/phase04/README.md) | How predictable is a periodic disturbance? | [Endpoint errors](../results/phase04/study_summary.json) |
| [Temporal stochastic wind](studies/phase05/README.md) | How do one-step decisions relate to trajectory error? | [Prediction results](../results/phase05/prediction_all_methods.csv) |
| [Spatial wind I](studies/phase06/README.md) | What changes under a relative-cost learning objective? | [Per-field costs](../results/phase06/H/CONTROL_ROOTS.csv) |
| [Spatial wind II](studies/phase07/README.md) | Does a longer optimization schedule alter the decision outcome? | [Paired comparisons](../results/phase07/D/CONTRASTS.csv) |
| [Wind tracking with feedback](../results/wind-tracking/README.md) | What does forecasting add at equal control authority? | [RotorPy](../results/wind-tracking/rotorpy/CONTRASTS.csv) · [Crazyflow](../results/wind-tracking/crazyflow/CONTRASTS.csv) |

The numbered study directories provide stable identifiers for the data and code. Field identifiers are scoped to their evaluation set.

[Methods](methodology.md) · [Reproduction](reproduction.md) · [Evaluation scope](limitations.md) · [Software and data](../README.md)
