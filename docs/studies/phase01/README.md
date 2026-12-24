# Actuation delay and physics prediction

## Design

The planar quadrotor uses known dynamics and a fixed 20 ms execution delay. Queue-aware control includes the pending action in its state. Prediction compares nonlinear physical models and three independently initialized MLPs on 30 new confirmation trajectories.

## Findings

Explicit queue modeling improved tracking completion under the tested delay. At 0.8 s, macro terminal position RMSE was 1.308 mm for symbolic nonlinear physics and 19.169, 45.233 and 50.686 mm for the three MLPs. The later link-cache audit qualifies the implementation context of the original evaluation.

## Data and evaluation

[Summary data](../../../results/overview.json) · [Reproduction guide](../../reproduction.md) · [Bundle index](../../../artifacts/manifest.json)
