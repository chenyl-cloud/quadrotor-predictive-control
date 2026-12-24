"""Recompute closed-loop costs from published arrays, without running a simulator."""

import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from uavpc.control.feedback import native_compensation, native_targets, pulse
from uavpc.evaluation.tracking import score_trace
from uavpc.io.artifacts import sha256


ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ("temporal-control", "spatial-i", "spatial-ii", "wind-rotorpy", "wind-crazyflow")


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def rows(relative):
    with (ROOT / "results" / relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(value, expected, label):
    np.testing.assert_allclose(value, np.asarray(expected, float), rtol=1e-12, atol=1e-10, err_msg=label)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def records(folder, bundle):
    """Validate the archive before reading numeric members directly from it."""
    meta = next(x for x in load("artifacts/manifest.json")["assets"] if x["id"] == bundle)
    path = folder / meta["filename"]
    require(sha256(path) == meta["sha256"], f"Digest mismatch for {bundle}")
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            parts = item.name.split("/")
            if bundle == "wind-crazyflow":
                keep = parts[-1] != "SOURCE.npz"
            elif bundle == "wind-rotorpy":
                keep = parts[-1] == "trajectory.npz"
            else:
                keep = parts[0] == "control"
            if keep:
                with archive.extractfile(item) as stream:
                    content = stream.read()
                with np.load(io.BytesIO(content), allow_pickle=False) as arrays:
                    yield parts, arrays


def temporal(folder):
    expected = load("results/phase05/RESULTS.json")["scientific_endpoints"]["control_primary"]
    meta = {r["id"]: r for r in load("data/splits/phase05.json") if r["closed_loop"]}
    results = defaultdict(dict)
    for parts, z in records(folder, "temporal-control"):
        field, method = parts[1:3]
        value = score_trace(z["states"], z["issued"], kind=meta[field]["reference"])
        require(value.failure_tick is None and field not in results[method], field)
        check(value.stage_costs, z["scored_step_cost"], "/".join(parts))
        results[method][field] = value.cost
    require(results.keys() == expected.keys() and len(meta) == 24, "Temporal design")
    for method, ref in expected.items():
        require(results[method].keys() == meta.keys(), method)
        check(np.mean(list(results[method].values())), ref["mean"], method)
    return 120


def spatial(folder, first):
    phase = "phase06" if first else "phase07"
    bundle = "spatial-i" if first else "spatial-ii"
    meta = {r["id"]: r for r in load(f"configs/{phase}/test_protocol.json")["test_metadata_rows"]
            if r["closed_loop"]}
    costs = {}
    groups = defaultdict(list)
    for parts, z in records(folder, bundle):
        key = parts[1]
        method, field = key.split("--")[:2]
        require(key not in costs and meta[field]["action_weight"] == 0.01, key)
        value = score_trace(z["states"], z["issued"], kind=meta[field]["reference"])
        costs[key] = value.cost
        if first:
            role = {"rule-fixed-center": "fixed_center", "classic-nominal": "nominal"}.get(method)
            groups[field, role or method.split("-")[1]].append(value.cost)
    if first:
        expected = rows("phase06/H/CONTROL_ROOTS.csv")
        require(len(expected) == len(meta) == 36 and len(costs) == 504, "Spatial test I design")
        for row in expected:
            for role in ("nominal", "fixed_center", "relative", "anchor", "absolute", "direct"):
                values = groups[row["root"], role]
                require(len(values) == (1 if role in ("nominal", "fixed_center") else 3), role)
                check(np.mean(values), row[role], f"{row['root']}/{role}")
    else:
        cases = rows("phase07/D/CASE_COSTS.csv")
        require(len(costs) == 912 and len(cases) == 1008 and len(meta) == 48, "Spatial test II design")
        require({r["canonical_case"] for r in cases} == costs.keys(), "Unmatched trajectory")
        for row in cases:
            key = row["canonical_case"]
            require(key.split("--")[1] == row["root"], key)
            check(costs[key], row["fixed_horizon_cost"], key)
            groups[row["root"], row["role"]].append(costs[key])
        expected = rows("phase07/D/ROOT_COSTS.csv")
        require(len(groups) == len(expected) == 432, "Spatial test II aggregation")
        for row in expected:
            field, role = row["root"], row["role"]
            check(np.mean(groups[field, role]), row["fixed_horizon_cost"], f"{field}/{role}")
    return len(costs)


def rotorpy(folder):
    expected = {(r["root"], r["condition"]): r
                for r in rows("wind-tracking/rotorpy/ROOT_CONDITIONS.csv")}
    require(len(expected) == 1344, "RotorPy design")
    failed = 0
    fields = ("cost", "position", "velocity", "action", "stage_cap", "terminal",
              "failure_fill", "penalty", "valid_seconds", "position_rmse_m")
    for parts, z in records(folder, "wind-rotorpy"):
        key = (parts[2], "/".join(parts[4:-1]))
        row = expected.pop(key)
        result = score_trace(z["states"], z["issued"])
        recorded = int(row["failure_tick"]) if row["failure_tick"] else None
        require(result.failure_tick == recorded, f"Failure time mismatch {key}")
        failed += int(recorded is not None)
        check([getattr(result, k) for k in fields], [row[k] for k in fields], str(key))
    require(not expected and failed == 344, "RotorPy trace coverage or failure count")
    return 1344


def check_targets(arrays, role, policy, parameters):
    """Reconstruct the issued acceleration targets, conditional on recorded choices."""
    decisions = arrays["decisions"]
    ticks, chosen, halves = decisions[:, [0, 1, 3]].astype(int).T
    np.testing.assert_array_equal(ticks, np.arange(100, 1100, 10))
    require(np.all((chosen >= 0) & (chosen < 9)), "Invalid action index")
    targets = native_targets(np.arange(1100))
    if role != "fixed":
        prior = arrays["states"][ticks * 5 - 1]
        estimates = arrays["wind_estimates"][ticks - 1]
        observer = native_compensation(prior, estimates, parameters["body_linear_drag_N_per_m_s"],
                                       parameters["mass_kg"])
        targets[100:, 6:9] += np.repeat(observer, 10, axis=0)
    levels = np.asarray(policy["candidate_acceleration_levels_m_s2"])
    amplitude = levels[chosen] / 2.0**halves
    targets[100:, 6] += (amplitude[:, None] * pulse()).reshape(-1)
    check(targets, arrays["targets"], role)


def crazyflow(folder):
    base = "results/wind-tracking/crazyflow/"
    design = load(base + "design.json")
    parameters = load(base + "parameters.json")["checks"]
    hover = design["engine"]["hover_rpm"]
    expected = {(r["root"], r["role"]): r for r in rows("wind-tracking/crazyflow/DIAGNOSTICS.csv")}
    require(len(expected) == 192, "Crazyflow design")
    for parts, z in records(folder, "wind-crazyflow"):
        role = Path(parts[-1]).stem
        key = (parts[2], role)
        row = expected.pop(key)
        result = score_trace(z["states"], z["issued"], hover_rpm=hover)
        require(result.failure_tick is None and not row["failure_native_step"], str(key))
        check(
            [result.cost, result.position, result.velocity, result.action, result.terminal,
             result.stage_cap, result.failure_fill, result.penalty, result.valid_seconds,
             result.position_rmse_m, result.action_at_boundaries],
            [row[k] for k in ("J_total", "J_pos", "J_vel", "J_act", "J_terminal", "J_stage_cap",
                               "J_failure_fill", "J_penalty", "valid_scored_seconds", "rmse_position_m",
                               "J_act_at_100ms_boundaries")], str(key)
        )
        check(result.position_by_axis, [row[f"J_pos_{axis}"] for axis in "xyz"], str(key))
        check(result.rmse_by_axis, [row[f"rmse_{axis}_m"] for axis in "xyz"], str(key))
        check_targets(z, role, design["policy"], parameters)
    require(not expected, "Missing Crazyflow traces")
    return 192


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path, help="Directory of versioned tar.gz files")
    parser.add_argument("--bundle", choices=BUNDLES, help="Default: check all five trajectory bundles")
    args = parser.parse_args()
    checks = {"temporal-control": temporal,
              "spatial-i": lambda folder: spatial(folder, True),
              "spatial-ii": lambda folder: spatial(folder, False),
              "wind-rotorpy": rotorpy, "wind-crazyflow": crazyflow}
    total = 0
    for name in ([args.bundle] if args.bundle else BUNDLES):
        count = checks[name](args.archives)
        print(f"{name}   {count} distinct trajectories verified", flush=True)
        total += count
    print(f"Verified {total} distinct trajectories")
