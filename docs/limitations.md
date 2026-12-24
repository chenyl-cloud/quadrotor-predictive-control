# Evaluation scope

## Interpreting prediction errors

Recorded command sequences, candidate branches and rolling decisions address distinct questions. Endpoint error under recorded commands measures prediction for that sequence. Decision quality also depends on the ordering of candidate costs. Closed-loop evaluation includes the state distribution induced by successive actions.

The [delay study](studies/phase01/README.md) documents the simulator's link-state cache. The [motor study](studies/phase02/README.md) reports reliability counts for known and estimated parameters. The [uncertainty study](studies/phase03/README.md) includes a zero difference in average regret. These results delimit the settings in which each comparison applies.

## Timing and control

The temporal-wind benchmark recorded 12,000 decisions exceeding the 100 ms interval. Execution time depends on hardware, batching and the implementation. In the wind-tracking comparisons, a paused clock, fixed latency, measured request times and zero injected delay define separate conditions. Failure costs can dominate a mean. Read timing, failure counts and paired cost differences together.

## Transfer between simulators

Each simulator uses its own vehicle parameters, aerodynamic response, command conventions and set of 48 wind fields. The fixed-center comparison measures the combined controller. The equal-authority comparison measures a change of forecast within the same action interface. Axis-specific, duration-stratified and intervention summaries provide descriptive diagnostics. Assigning a causal effect to a particular plant parameter would require a matched intervention.

## Available reproduction paths

The software provides saved-array evaluation, model inference, paired statistical checks and figure regeneration. The [reference implementations](../reference/README.md) document selected controller and simulator components. End-to-end model fitting, full experiment orchestration, hardware timing certification and physical flight validation are outside the release's tested scope.
