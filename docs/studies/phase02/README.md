# Motor identification from control history

## Design

An unknown motor time constant is shared across the actuators and held constant within each episode. A causal estimator uses completed state and action transitions. The study separately evaluates control reliability and prediction under matched inputs.

## Findings

The 60 matched instances yielded the following completion counts.

| Parameter information | Completed without violations | Fraction |
| --- | ---: | ---: |
| Known motor time constant | 60/60 | 100.0% |
| Causal updates | 44/60 | 73.3% |
| No updates | 0/60 | 0.0% |

The two-sided 95% interval for the causal controller was 60.34% to 83.93%, below the prespecified reliability target of 95%. In the restricted noiseless, on-grid prediction comparison, causal identification matched the true-parameter reference under the same interface.

## Data and evaluation

[Counts, intervals and test definitions](../../../results/phase02/confirmation_summary.json) · [Reproduction guide](../../reproduction.md) · [Bundle index](../../../artifacts/manifest.json)
