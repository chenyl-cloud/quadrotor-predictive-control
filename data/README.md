# Simulation data

The repository includes two small [sample arrays](samples/), their [provenance](samples/sample_provenance.json), [array schemas](schemas/) and [figure inputs](figure-inputs/). Versioned archives separate trajectory data from model parameters. The [registry](../artifacts/manifest.json) lists exact byte counts, download URLs and hashes. Each row links to the full member index.

| Bundle | Files | Contents |
| --- | ---: | --- |
| [delay-and-motors](../artifacts/delay-and-motors.json) | 516 | Delayed actuation, motor response, predictions and resampling inputs |
| [uncertainty-and-periodic](../artifacts/uncertainty-and-periodic.json) | 1,104 | Model uncertainty and periodic wind trajectories |
| [temporal-control](../artifacts/temporal-control.json) | 280 | Temporal wind, candidate branches and control outcomes |
| [spatial-i](../artifacts/spatial-i.json) | 624 | 120 offline fields and 504 distinct closed-loop trajectories |
| [spatial-ii](../artifacts/spatial-ii.json) | 1,032 | 120 offline fields and 912 distinct closed-loop trajectories |
| [wind-rotorpy](../artifacts/wind-rotorpy.json) | 1,440 | 48 wind fields, common prefixes and 1,344 trajectories |
| [wind-crazyflow](../artifacts/wind-crazyflow.json) | 240 | 48 wind inputs and 192 trajectories |
| [temporal-models](../artifacts/temporal-models.json) | 21 | Inference checkpoints |
| [prediction-weights](../artifacts/prediction-weights.json) | 39 | Named tensor arrays for delay and spatial prediction |

A field or environment is the independent unit for paired comparisons. Files within a field can represent multiple policies, seeds, candidate branches or shared inputs. The number of files therefore differs from the number of independent observations. Shared policy trajectories can serve multiple comparisons.

## Reading a numerical archive

Extract a bundle using the [reproduction guide](../docs/reproduction.md). The following example reads a Crazyflow trace after extraction into scratch/wind.

~~~python
from pathlib import Path
import numpy as np

path = Path("scratch/wind/crazyflow/roots/a4-ext-000/dob.npz")
with np.load(path, allow_pickle=False) as arrays:
    for key in arrays.files:
        print(key, arrays[key].shape, arrays[key].dtype)
~~~

The data archives preserve numerical fields. Descriptive metadata and provenance are provided separately from the arrays. A SHA-256 field in a member index identifies the distributed file. For the identifier of a source measurement or model before export, consult its provenance record.

[Data license](LICENSE) · [Models](../models/README.md) · [Result definitions](../docs/methodology.md)
