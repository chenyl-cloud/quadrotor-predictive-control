# Prediction and control under temporal stochastic wind

## Design

The study uses 120 training, 40 development and 80 independent offline test environments. It evaluates 21 learned models and classical references across 27 offline configurations. The closed-loop evaluation comprises 120 episodes across 24 independent environments and five controller configurations.

## Findings

| Method | 0.5 s mean endpoint error (mm) | Mean 10 s closed-loop cost |
| --- | ---: | ---: |
| Nominal zero-wind physics | 15.223611 | 0.142157773 |
| AR(4) | 9.687927 | 0.144458989 |
| Instantaneous hybrid MLP, three-seed mean | 9.845718 | 0.160031003 |

The AR reference had the lowest endpoint error among these methods. Nominal physics had the lowest closed-loop cost. Longer histories and more training environments yielded nonmonotonic test error. All 12,000 measured decisions exceeded the 100 ms interval.

## Data and evaluation

[Summary data](../../../results/overview.json) · [Reproduction guide](../../reproduction.md) · [Bundle index](../../../artifacts/manifest.json)
