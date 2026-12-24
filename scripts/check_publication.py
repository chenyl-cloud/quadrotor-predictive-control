"""Validate the numerical release registry, scientific references and local links."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import unquote, urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "artifacts"
URL = "https://github.com/chenyl-cloud/quadrotor-predictive-control"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_bundles():
    registry = read(REGISTRY / "manifest.json")
    version = registry["release"]
    require(version == "v" + registry["version"], "Version mismatch")
    require(URL.endswith("/" + registry["repository"]), "Repository mismatch")
    sums = {}
    for line in (REGISTRY / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        checksum, name = line.split()
        require(name not in sums, f"Duplicate digest for {name}")
        sums[name] = checksum
    counts = {
        "delay-and-motors": 516, "uncertainty-and-periodic": 1104,
        "temporal-control": 280, "spatial-i": 624, "spatial-ii": 1032,
        "wind-rotorpy": 1440, "wind-crazyflow": 240,
        "temporal-models": 21, "prediction-weights": 39,
    }
    assets = registry["assets"]
    require(len(assets) == len(sums) == len(counts), "Archive count mismatch")
    require({x["id"] for x in assets} == counts.keys(), "Unexpected bundle IDs")
    for row in assets:
        key = row["id"]
        name = row["filename"]
        require(name == f"{key}-{version}.tar.gz", name)
        require(row["url"] == f"{URL}/releases/download/{version}/{name}", name)
        require(row["bytes"] > 0 and sums[name] == row["sha256"], name)
        require(re.fullmatch("[0-9a-f]{64}", sums[name]), name)
        index = REGISTRY / f"{key}.json"
        require(digest(index) == row["index_sha256"], f"Index digest: {key}")
        files = read(index)["files"]
        members = {item["path"]: item for item in files}
        require(len(members) == len(files) == row["files"] == counts[key], key)
        for filename, info in members.items():
            path = PurePosixPath(filename)
            require(path.is_relative_to(".") and ".." not in path.parts, filename)
            require(path.as_posix() == filename and "\\" not in filename and ":" not in filename, filename)
            require(path.suffix in {".npz", ".npy", ".pt"}, filename)
            require(info["bytes"] > 0 and re.fullmatch("[0-9a-f]{64}", info["sha256"]), filename)
        card = {"temporal-models": "registry", "prediction-weights": key}.get(key)
        if card:
            models = read(ROOT / "models" / f"{card}.json")["models"]
            require(len(models) == len(members), card)
            require({m["path"] for m in models} == members.keys(), card)
            for model in models:
                require(model["sha256"] == members[model["path"]]["sha256"], model["path"])
    return len(assets), sum(counts.values())


def check_sources():
    base = ROOT / "results/wind-tracking"
    for rel, wanted in read(base / "inputs.sha256.json").items():
        path = (base / rel).resolve()
        require(path.is_relative_to(base) and digest(path) == wanted, rel)
    for group, expected in [("rotorpy", 10), ("crazyflow", 4)]:
        with (base / group / "CONTRASTS.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        require(len(rows) == expected, group)
        for row in rows:
            counts = [int(row.get(x) or 0) for x in ("lower", "higher", "equal", "tied")]
            require(sum(counts) == int(row["roots"]) == 48, row["comparison"])
    for file in (ROOT / "data/samples").glob("*.npz"):
        with np.load(file, allow_pickle=False) as arrays:
            require(arrays.files, file.name)
            for name in arrays.files:
                require(np.isfinite(arrays[name]).all(), name)


def check_links():
    folders = ("docs", "data", "models", "results", "reference", ".github")
    documents = list(ROOT.glob("*.md"))
    for folder in folders:
        documents.extend((ROOT / folder).rglob("*.md"))
    links = 0
    for doc in documents:
        if "external" in doc.relative_to(ROOT).parts:
            continue
        body = doc.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)\s]+)\)", body):
            address = urlsplit(target)
            if address.scheme:
                require(address.scheme == "https", target)
                continue
            path = (doc.parent / unquote(address.path)).resolve() if address.path else doc
            require(path.is_relative_to(ROOT) and path.exists(), f"{doc.name} -> {target}")
            if address.fragment:
                text = path.read_text(encoding="utf-8").lower()
                require(f" {address.fragment.replace('-', ' ')}\n" in text, target)
            links += 1
    return links


if __name__ == "__main__":
    bundles, files = check_bundles()
    check_sources()
    links = check_links()
    print(f"Verified {bundles} bundles, {files} indexed files and {links} local links")
