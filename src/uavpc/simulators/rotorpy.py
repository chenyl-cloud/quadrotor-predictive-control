"""Optional RotorPy adapter. The NumPy model runs independently."""

from copy import deepcopy
from functools import lru_cache
import importlib
import os
from pathlib import Path
import sys


@lru_cache(maxsize=1)
def _load():
    source = os.environ.get("UAVPC_ROTORPY_SOURCE")
    if not source:
        raise RuntimeError("Set UAVPC_ROTORPY_SOURCE to the checkout in third_party/sources.lock.json.")
    root = Path(source).resolve()
    if not (root / "rotorpy/vehicles/multirotor.py").is_file():
        raise RuntimeError("Expected a RotorPy checkout at UAVPC_ROTORPY_SOURCE.")
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module("rotorpy.vehicles.multirotor")
        params = importlib.import_module("rotorpy.vehicles.crazyflie_params")
        if not all(Path(m.__file__).resolve().is_relative_to(root) for m in (module, params)):
            raise RuntimeError("A different RotorPy distribution was already imported.")
        return module.Multirotor, params.quad_params
    finally:
        sys.path.remove(str(root))


def __getattr__(name):
    if name == "Multirotor":
        return _load()[0]
    raise AttributeError(name)


def parameters():
    """Return a separate copy of the reference parameters for each caller."""
    result = deepcopy(_load()[1])
    if result["motor_noise_std"] != 0.0:
        raise ValueError("The reference model requires zero motor noise")
    return result
