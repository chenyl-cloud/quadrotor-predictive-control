# Model inventory

Two archives provide 60 model exports. Each registry identifies its files by relative path and digest. Source digests distinguish the original checkpoints from the exported inference data.

## Temporal wind

The [temporal registry](registry.json) records the architecture, history length, training seed and parameter file of each of 21 hybrid models. The [inference example](../docs/reproduction.md) uses the instantaneous predictor with seed 7101. It accepts the current state, issued motor commands and observation history, then returns a candidate-by-time array of 17-component states.

Use PyTorch's restricted loading mode with trusted files and strict state-dictionary loading. Run in evaluation mode at double precision for the supplied regression. The reference sample covers one archived decision. Aggregate results use the full [temporal test set](../docs/studies/phase05/README.md).

## Delay and spatial prediction

The [array registry](prediction-weights.json) lists 39 parameter exports. They include three delay predictors, the spatial prediction models, single-factor ablations, longer-training variants and post-training direct-score comparisons. Each NPZ member is named after a parameter or buffer in a state dictionary. Read with NumPy and object loading disabled. Match the architecture and normalization to the corresponding [configuration](../configs/) before inference.

The distinction between a development-selected checkpoint and a checkpoint selected after score-head training matters for direct scoring. The [spatial comparison](../docs/studies/phase07/README.md) documents the behavior of the evaluated policies.

## Use and interpretation

These exports support inspection of the learned parameters and numerical inference. Optimizer state and resumable training sessions are outside their scope. Use the [simulation data](../data/README.md) to interpret the test distribution and read [evaluation boundaries](../docs/limitations.md) before applying any model to other vehicles.
