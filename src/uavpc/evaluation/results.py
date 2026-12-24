"""Recompute a registered endpoint from saved prediction/true arrays."""
import numpy as np

def endpoint_error(prediction, truth):
    prediction, truth = np.asarray(prediction), np.asarray(truth)
    if prediction.shape != truth.shape or prediction.shape[-1] != 17:
        raise ValueError("Expected equal (..., time, 17) arrays")
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError("Invalid entries cannot be silently omitted")
    return np.linalg.norm(prediction[..., -1, :3]-truth[..., -1, :3], axis=-1)

def verify_manifest(root, manifest):
    from uavpc.io.artifacts import sha256
    from pathlib import Path
    root = Path(root).resolve()
    failures = []
    for row in manifest["files"]:
        path = (root/row["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Manifest path escapes root")
        if not path.is_file() or sha256(path) != row["sha256"]:
            failures.append(row["path"])
    return failures
