# Spatial stochastic wind, test set I

## Design

The controller compares nine local plans under action-conditioned spatial wind. The study uses 21 learned fits and 120 independent offline environments with 1,080 origins and 2,880 evaluations. The closed-loop subset uses 36 independent environments and 504 unique episodes. The action-change weight is 0.01.

## Findings

| Controller | Mean closed-loop cost |
| --- | ---: |
| Nominal physics | 0.09014666281116729 |
| Relative-cost model, three-seed mean | 0.09076403648753997 |
| Direct scoring and fixed center | 0.0792242079 |

The relative-cost model's mean cost is 0.6849% higher than nominal physics (95% paired interval [0.2718%, 1.0803%]). The direct-scoring checkpoint selected at update 400 precedes cost-head training. It selected the center in 10,800 decisions. States, commands and errors matched fixed-center feedback across all 108 saved pairs.

The world-model checkpoints reached the 1,700-update budget boundary. The independent test used a paused simulation clock. A separate development comparison that included measured delays recorded 24 boundary failures.

## Data and evaluation

[Paired costs](../../../results/phase06/H/CONTROL_ROOTS.csv) · [Reproduction guide](../../reproduction.md) · [Bundle index](../../../artifacts/manifest.json)
