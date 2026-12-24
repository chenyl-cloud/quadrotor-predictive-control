# Third-party software

The following upstream revisions identify the simulator implementations used in the studies. Each link is pinned to a commit. The numerical and statistical examples have no dependency on a separate simulator checkout.

| Simulator | Revision | Role | License |
| --- | --- | --- | --- |
| [safe-control-gym](https://github.com/learnsyslab/safe-control-gym/tree/6b5391d014f36fdfa0f9d22d92c77387e5274308) | 6b5391d | Actuation delay and motor dynamics | [MIT](third_party/licenses/safe-control-gym-MIT.txt) |
| [RotorPy](https://github.com/spencerfolk/rotorpy/tree/40b09697a6a1596d404a67f459941d46a39eedd3) | 40b0969 | Wind disturbance, quadrotor dynamics and control | [MIT](third_party/licenses/rotorpy-MIT.txt) |
| [Crazyflow](https://github.com/learnsyslab/crazyflow/tree/c95f69bc54f830e859fee4ac5734bf571acd81f3) | c95f69b | Independent wind-tracking evaluation | [MIT](third_party/licenses/crazyflow-MIT.txt) |

The [source lock](third_party/sources.lock.json) records full revision identifiers. Changes to the upstream simulation environment are separated from the application package in [reference](reference/README.md). Keep the applicable notices when redistributing these materials. Installed Python dependencies retain their respective licenses.
