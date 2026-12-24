# Reference implementations

The [control modules](control/) expose selected delay, queue and actuator calculations. They retain the numerical conventions of the individual experiments. The condensed quadratic program requires CasADi. Set the Python import path to this directory for imports from the control package.

The [safe-control-gym patches](patches/safe-control-gym/) describe simulator changes relative to the [recorded revision](../third_party/sources.lock.json). Apply a patch only after checking its base and inspecting the changes in a separate checkout.

The [maintained Python package](../src/uavpc/) provides the runnable dynamics and prediction utilities. [Wind-tracking data](../results/wind-tracking/README.md) support numerical verification from saved measurements. These components do not constitute a complete training or simulator orchestration suite.

## Optional RotorPy adapter

Set the environment variable UAVPC_ROTORPY_SOURCE to a checkout of the pinned RotorPy revision with its Python dependencies installed. The adapter loads the reference Multirotor class and Crazyflie parameters when requested. Core numerical tests use the self-contained dynamics implementation.
