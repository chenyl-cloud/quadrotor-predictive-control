# Prediction under periodic wind

## Design

RotorPy supplies the known quadrotor dynamics and motor speeds. A single unknown sinusoidal wind component drives the disturbance. Sixty episodes are split into 24 reserved training, 12 development and 24 evaluation episodes. Prediction conditions on recorded commands.

## Findings

The 0.5 s mean endpoint errors are 24.10 mm for zero-wind physics and 7.58 mm for causal wind holding. A harmonic estimate from past observations reaches an error of approximately 5.708 × 10⁻⁹ m. This residual reflects numerical replay under the matched simulation model. The harmonic model's development error was below the 1 mm threshold for adding a learned predictor. The study completed the prediction comparison using the classical models.

## Data and evaluation

[Summary data](../../../results/overview.json) · [Reproduction guide](../../reproduction.md) · [Bundle index](../../../artifacts/manifest.json)
