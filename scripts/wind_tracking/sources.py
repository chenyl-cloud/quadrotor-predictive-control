"""Load published experimental inputs and check their integrity."""
import csv
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["UAV_WIND_DATA"]).resolve() if "UAV_WIND_DATA" in os.environ else HERE.parents[1] / "results" / "wind-tracking"
A0 = "development"
A1 = "development"
A2 = "development"
A3 = "rotorpy"
A4 = "crazyflow"
PREP = "crazyflow"
V12 = A3
DEV12 = "development"
RAW = "crazyflow/roots"
AR = "dob_gate__ar4"
NOM = "dob_gate__nominal"
LEARN = "dob_gate__relative_extended"
ROLES = ("fixed", "dob", NOM, AR)


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def data(path):
    return json.loads((ROOT / path).read_bytes())


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def dump(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def verify_sources():
    manifest = json.loads((ROOT / "inputs.sha256.json").read_bytes())
    for name, checksum in manifest.items():
        if sha(ROOT / name) != checksum:
            raise ValueError(f"Source drift: {name}")
    return manifest
