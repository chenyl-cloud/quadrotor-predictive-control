"""Predeclared root-paired descriptive uncertainty; no data loading or fitting.

Independent root groups are the resampling unit. Three training seeds may be
reduced within each root, but their dispersion is reported separately. Missing
or failed endpoints never disappear from the registered denominator.
"""
import numpy as np

BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 650001
CONFIDENCE = .95


def seed_summary(values):
    """Input (three training seeds, independent roots); no lucky-seed choice."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[0] != 3 or x.shape[1] < 1:
        raise ValueError("Expected all three registered training seeds by root")
    finite = np.isfinite(x)
    result = {"seed_denominator": 3, "root_denominator": x.shape[1],
              "finite_values": int(finite.sum()), "value_denominator": int(x.size),
              "seed_reduction": "equal mean of all3 within each root"}
    if not finite.all():
        return dict(result, status="FAIL_ENDPOINT_UNAVAILABLE", root_mean=None,
                    by_seed_mean=None, mean=None, training_seed_std=None)
    by_seed = x.mean(axis=1)
    return dict(result, status="COMPLETE", root_mean=x.mean(axis=0).tolist(),
                by_seed_mean=by_seed.tolist(), mean=float(by_seed.mean()),
                training_seed_std=float(by_seed.std(ddof=1)))


def paired_interval(method, reference, root_ids, draws=BOOTSTRAP_DRAWS,
                    seed=BOOTSTRAP_SEED, confidence=CONFIDENCE):
    """Percentile interval of paired method-reference root means.

    A deterministic private Generator preserves global NumPy RNG. Callers must
    supply exactly the frozen root list, never candidate/window-level values.
    The interval conditions on the saved training seeds; it does not estimate
    uncertainty over all possible training runs or establish significance.
    """
    a, b = np.asarray(method, dtype=float), np.asarray(reference, dtype=float)
    ids = list(root_ids)
    if (a.ndim != 1 or b.shape != a.shape or len(ids) != len(a) or not ids
            or len(set(ids)) != len(ids)):
        raise ValueError("Exactly one paired value per unique independent root")
    if isinstance(draws, (bool, np.bool_)) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Positive integer bootstrap draw count required")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be strictly between zero and one")
    finite = np.isfinite(a) & np.isfinite(b)
    out = {"root_denominator": len(ids), "root_ids": ids, "finite_pairs": int(finite.sum()),
           "comparison": "method minus reference; negative favors method",
           "draws": int(draws), "seed": int(seed), "confidence": float(confidence),
           "interval": "root-paired percentile; conditional on frozen training seeds",
           "resampling_unit": "independent root, preserving method/reference pairing"}
    if not finite.all():
        return dict(out, status="FAIL_ENDPOINT_UNAVAILABLE", difference=None,
                    low=None, high=None,
                    unavailable_roots=[ids[i] for i in np.flatnonzero(~finite)])
    delta = a-b
    rng = np.random.default_rng(seed)
    distribution = np.empty(draws)
    # Bounded allocation; batch size does not alter RNG sequence or results.
    for start in range(0, draws, 512):
        size = min(512, draws-start)
        index = rng.integers(0, len(ids), size=(size, len(ids)))
        distribution[start:start+size] = delta[index].mean(axis=1)
    alpha = (1-confidence)/2
    low, high = np.quantile(distribution, (alpha, 1-alpha), method="linear")
    return dict(out, status="COMPLETE", difference=float(delta.mean()),
                low=float(low), high=float(high), unavailable_roots=[])
