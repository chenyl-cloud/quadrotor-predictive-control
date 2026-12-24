# Spatial stochastic wind, test set II

## Design

The longer-training comparison uses the same spatial-wind model and nine local action plans as test set I, with a separate set of wind fields. Twelve model runs extend from 1,700 to 5,100 optimizer updates. Six meet the registered finite-window stability criterion. The independent evaluation uses 120 new offline environments and 48 control environments, with 12 control environments per stratum.

The offline evaluation contains 2,280 unique model–environment evaluations and 2,520 configured roles. The closed-loop evaluation contains 912 unique episodes for 1,008 roles. Identical configurations share their recorded result.

## Findings

| Comparison | Estimate |
| --- | --- |
| Pairwise candidate-cost RMSE, 1,700 to 5,100 updates | 0.012092 to 0.008950 on the same 120 offline environments |
| Extended relative-cost model versus nominal physics | +0.5373% mean cost, 95% paired interval [+0.2949%, +0.7927%] |
| Extended versus original relative-cost model on the same control environments | +0.000135097 mean cost, individual interval [−0.000036800, +0.000318052], Holm-adjusted p = 0.3249 |

The 48-environment analysis averages three fixed seeds within each environment. Direct scoring for seed 7103 selected update 400 and exactly matched center feedback on all 48 environments. Its trained-only comparison uses update 4,400. Approximately 85% of the action-change cost for the relative-cost and nominal controllers occurs at replanning boundaries. This component measures normalized motor-command variation.

The independent test used a paused simulation clock. Measured time exceeded 100 ms in 67,104 of 91,200 requests. Test sets I and II are separate environment cohorts. Comparisons between training budgets use paired environments within test set II.

![Paired cost contrasts, including the extended relative-cost model, nominal physics and the fixed-center control](../../assets/spatial-wind-test-ii-contrasts.png)

The top row compares models in thousandths of a cost unit. The remaining panels use separate horizontal scales for comparisons with fixed center.

## Data and evaluation

[Paired contrasts](../../../results/phase07/D/CONTRASTS.csv) · [Reproduction guide](../../reproduction.md) · [Bundle index](../../../artifacts/manifest.json)
