# Reproducing the numerical results

Run commands from a source checkout. The command-line program reads the repository's data and result directories. A new virtual environment and an empty output directory keep each run separate.

## 1. Core checks

Use Python 3.10 or 3.12 on Linux. The package specifies compatible NumPy and SciPy releases in [pyproject.toml](../pyproject.toml).

For a version-matched installation, [Linux CPU constraints](../constraints/linux-py310.txt) record the tested Python 3.10 numerical, test and plotting dependencies. Pass -c constraints/linux-py310.txt to pip in the installation commands. The optional checkpoint regression used PyTorch 2.8.0+cpu.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
mkdir -p scratch
python -m pytest -q tests/test_release.py tests/test_feedback.py
python scripts/check_publication.py
uavpc results
uavpc demo --output scratch/hover.npz
uavpc reproduce --sample data/samples/p5_prediction.npz --output scratch/score.json
python examples/compare_predictions.py
python scripts/wind_tracking/verify_statistics.py
~~~

| Check | Expected observation |
| --- | --- |
| Hover | Ten finite numerical steps |
| Sample endpoint | 0.008152459600904691 m at a single saved origin |
| Spatial tests I and II | +0.6849% and +0.5373% relative to nominal physics |
| Wind tracking | 12 paired contrasts and both families of Holm adjustments |

Repeated runs require unused output names. In the spatial example, let L and N denote the two policies' costs averaged over the same set of fields. The reported percentage is 100 × (L/N − 1). Per-field seeds have already been aggregated in the input CSVs. See [methodology](methodology.md) for units and resampling.

## 2. Inspect and obtain bundles

~~~bash
uavpc artifacts list
uavpc artifacts fetch --bundle temporal-models --dest scratch/downloads --extract-to scratch/temporal
~~~

The downloader checks the SHA-256 digest of the archive, verifies the member index, and extracts into a fresh directory. It reuses an existing download only if its digest matches. Each bundle is independent. For offline use, copy the desired archive under its exact [registered filename](../artifacts/manifest.json) to the download directory before running the same command. The [data guide](../data/README.md) explains what each archive contains.

## 3. Reproduce a model prediction

Install PyTorch 2.8 for the appropriate hardware. CPU inference suffices for the numerical example.

~~~bash
python -m pip install -e ".[p5]"
export UAVPC_TEST_CHECKPOINT="$PWD/scratch/temporal/models/weights/instant-seed7101.pt"
uavpc predict --checkpoint "$UAVPC_TEST_CHECKPOINT" --sample data/samples/p5_inference.npz --output scratch/prediction.npz
python -m pytest -q tests/test_checkpoint.py
~~~

The regression checks all 9 × 50 × 17 prediction entries in double precision against the saved output. The [model guide](../models/README.md) distinguishes inference checkpoints from parameter arrays.

## 4. Reconstruct statistics and diagnostics

The core wind-tracking check uses the CSV files already in the repository. To reconstruct additional descriptive statistics from the Crazyflow command traces, unpack the external data into a new directory and add the corresponding numerical tables.

~~~bash
uavpc artifacts fetch --bundle wind-crazyflow --dest scratch/downloads --extract-to scratch/wind
cp -R results/wind-tracking/. scratch/wind/
UAV_WIND_DATA="$PWD/scratch/wind" python scripts/wind_tracking/diagnostics.py --verify
~~~

The environment variable applies only to that command. The diagnostic calculation reuses recorded states and commands. It performs no control rollouts.

### Trajectory verification

The five trajectory archives can stay compressed. To verify just one set, fetch the desired archive and add the same bundle ID with the option --bundle to the final command.

~~~bash
for bundle in temporal-control spatial-i spatial-ii wind-rotorpy wind-crazyflow
do
  uavpc artifacts fetch --bundle "$bundle" --dest scratch/downloads
done
python scripts/verify_trajectories.py --archives scratch/downloads
~~~

| Data | Distinct trajectories | Quantities checked against the distributed records |
| --- | ---: | --- |
| Temporal wind | 120 | Stage costs and five method means |
| Spatial wind I | 504 | Seed averages for each method and field |
| Spatial wind II | 912 | 1,008 role assignments and 432 field-by-role averages |
| RotorPy-derived tracking | 1,344 | Cost components, duration, position RMSE and failure ticks, including 344 early terminations |
| Crazyflow tracking | 192 | Cost components, three-axis errors, block transitions and the targets reconstructed from recorded choices |

The checker compares floating-point results with absolute tolerance 1e−10 and relative tolerance 1e−12. Discrete counts and failure ticks must agree exactly. The command reconstruction is conditional on the archived choice and public state history. It does not re-evaluate unselected candidates in a simulator.

[Tracking objective](../src/uavpc/evaluation/tracking.py) · [Feedback and candidate rules](../src/uavpc/control/feedback.py) · [Time grids](methodology.md#tracking-time-grids)

## 5. Rebuild the figures

Install the optional plotting dependencies. The Chinese figures require a locally installed Chinese font with embedding permission. Adjust the font path to the host installation.

~~~bash
python -m pip install -e ".[figures]"
export UAV_CJK_FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
python scripts/render_figures.py --font "$UAV_CJK_FONT" --output scratch/prediction-figures
python scripts/wind_tracking/plot_figures.py --lang en --out scratch/wind-figures
python scripts/wind_tracking/plot_figures.py --lang zh --out scratch/wind-figures
~~~

The first command for rendering produces 15 plots. For each language, the wind-tracking scripts generate eight figures, eight tables and their numerical source values. The [tabular references](../results/wind-tracking/tables/) allow direct comparison. Fonts and renderer versions can affect PDF bytes and line breaks.

## 6. Record provenance

Use the release tag, commit ID, [bundle checksums](../artifacts/SHA256SUMS), Python version, package versions and exact comparison or sample ID. Keep the original downloads separate from derived outputs. For simulator-dependent components, consult [third-party versions](../THIRD_PARTY_NOTICES.md) and [evaluation scope](limitations.md).
