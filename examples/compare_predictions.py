"""Recover two aggregate cost changes from paired field data, without a simulator."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results"


def paired_change(fields, left, expected_n):
    """Use the ratio of paired means, not the mean of field-wise ratios."""
    if len(fields) != expected_n:
        raise ValueError("Incomplete independent field set")
    lhs = [v[left] for v in fields.values()]
    rhs = [v["nominal"] for v in fields.values()]
    return 100 * (mean(lhs) / mean(rhs) - 1)


def compare():
    summary = json.loads((ROOT / "overview.json").read_text(encoding="utf-8"))
    with (ROOT / "phase06/H/CONTROL_ROOTS.csv").open(encoding="utf-8", newline="") as f:
        first = {}
        for row in csv.DictReader(f):
            if row["root"] in first:
                raise ValueError("Duplicate control field")
            first[row["root"]] = {k: float(row[k]) for k in ("relative", "nominal")}

    second = defaultdict(dict)
    with (ROOT / "phase07/D/ROOT_COSTS.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            field, role = row["root"], row["role"]
            if role in second[field]:
                raise ValueError(f"Duplicate pair {field}/{role}")
            second[field][role] = float(row["fixed_horizon_cost"])
    changes = [paired_change(first, "relative", 36), paired_change(second, "relative_extended", 48)]
    recorded = [summary["phase06"]["relative_minus_nominal_percent"],
                summary["phase07"]["relative_cost_percent_change"]]
    for actual, reference in zip(changes, recorded, strict=True):
        if not math.isclose(actual, reference, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"Cost change {actual} differs from {reference}")
    return changes


if __name__ == "__main__":
    for index, value in zip(("I", "II"), compare(), strict=True):
        print(f"Spatial test {index}   relative cost vs nominal   {value:+.4f}%")
