"""Causal classical wind predictors, with no privileged wind interface.

AR statistics and coefficients are fit only from caller-supplied training-root
series. The caller records those root IDs and selects order/ridge on dev data.
All history samples must be causal estimates of already completed transitions.
"""
import numpy as np
from uavpc.dynamics import physics
from uavpc.estimation.wind import harmonic as _harmonic

AR_ORDERS = (1, 2, 4)
AR_RIDGES = (1e-6, .001, .1)
AR_STD_FLOOR = 1e-6
METHODS = ("nominal", "hold", "harmonic", "ar")


class ClassicalForecastError(FloatingPointError):
    """Record this failure; never silently remove roots/candidates or clip wind."""


def _finite_array(value, name):
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(name + " must contain only finite public/causal values")
    return result


def fit_ar(series, order, ridge):
    """Fit a scalar AR with intercept, respecting independent root boundaries.

    Objective: mean squared standardized one-step error + ridge*||coef||^2.
    The intercept is not penalized. Lag order is newest-first. Mean/std use all
    provided training observations once, never additional roots/dev/test data.
    Returned values are JSON serializable; metadata reports exact observations,
    pairs, and root lengths, including too-short roots with zero usable pairs.
    """
    if isinstance(order, (bool, np.bool_)) or order not in AR_ORDERS or int(order) != order:
        raise ValueError("AR order must be one of 1, 2, 4")
    order = int(order)
    ridge = float(ridge)
    if not np.isfinite(ridge) or ridge not in AR_RIDGES:
        raise ValueError("AR ridge must be one of 1e-6, .001, .1")
    roots = [_finite_array(values, "training root series") for values in series]
    if not roots:
        raise ValueError("At least one training-root series is required")
    if any(values.ndim != 1 for values in roots):
        raise ValueError("Each root series must be a one-dimensional vector")
    lengths = [len(values) for values in roots]
    count = sum(lengths)
    pairs = sum(max(n-order, 0) for n in lengths)
    if count == 0 or pairs == 0:
        raise ValueError("No within-root training lag pairs")
    observations = np.concatenate(roots)
    mean = float(np.mean(observations))
    raw_std = float(np.std(observations, ddof=0))
    std = max(raw_std, AR_STD_FLOOR)
    matrices = []
    responses = []
    for values in roots:
        n = len(values)
        if n <= order:
            continue
        standardized = (values-mean)/std
        lagged = np.column_stack([standardized[order-1-j:n-1-j] for j in range(order)])
        matrices.append(np.column_stack((lagged, np.ones(n-order))))
        responses.append(standardized[order:])
    design = np.concatenate(matrices, axis=0)
    response = np.concatenate(responses)
    assert design.shape == (pairs, order+1) and response.shape == (pairs,)
    penalty = np.diag(np.r_[np.full(order, ridge), 0.])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        gram = (design.T @ design)/pairs + penalty
        rhs = (design.T @ response)/pairs
        fitted = np.linalg.solve(gram, rhs)
    if not np.isfinite(fitted).all():
        raise ClassicalForecastError("AR fit returned non-finite coefficients")
    return {"kind": "causal_scalar_ar", "order": order, "ridge": ridge,
            "coefficients": fitted[:order].tolist(), "intercept": float(fitted[-1]),
            "mean": mean, "std": std, "raw_std": raw_std,
            "std_floor": AR_STD_FLOOR, "std_ddof": 0,
            "n_series": len(roots), "series_lengths": lengths,
            "n_series_with_fit_samples": sum(n>order for n in lengths),
            "n_observations": count, "n_fit_samples": pairs,
            "lag_order": "newest first: coefficient[j] multiplies y[t-1-j]",
            "objective": "mean squared standardized one-step error + ridge*sum(coefficients**2); intercept unpenalized",
            "wind_clipping": "NONE"}


def _ar_parameters(model):
    if not isinstance(model, dict) or model.get("kind") != "causal_scalar_ar":
        raise ValueError("AR requires a fitted causal_scalar_ar dictionary")
    order = model.get("order")
    if order not in AR_ORDERS or isinstance(order, (bool, np.bool_)):
        raise ValueError("Invalid fitted AR order")
    coefficients = _finite_array(model["coefficients"], "AR coefficients")
    if coefficients.shape != (order,):
        raise ValueError("AR coefficient count differs from order")
    mean, std, intercept = map(float, (model["mean"], model["std"], model["intercept"]))
    if not np.isfinite((mean, std, intercept)).all() or std <= 0.:
        raise ValueError("Invalid AR normalization/intercept")
    return order, coefficients, mean, std, intercept


def wind_forecast(method, history, ar=None, steps=50):
    """Return scalar world-x wind estimates with shape (...,steps).

    History shape is (...,100), with the latest *completed* estimate last.
    There is no input for true current/future wind, generator state, or seed.
    Divergence raises explicitly; no clipping or silently omitted predictions.
    """
    if method not in METHODS:
        raise ValueError("Unknown ordinary causal method: " + str(method))
    if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    history = _finite_array(history, "completed history")
    if history.ndim < 1 or history.shape[-1] != 100:
        raise ValueError("History must have shape (...,100)")
    batch = history.shape[:-1]
    if method == "nominal":
        return np.zeros(batch+(steps,), dtype=np.float64)
    if method == "hold":
        return np.broadcast_to(history[..., -1:], batch+(steps,)).copy()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if method == "harmonic":
                values = np.stack([_harmonic(row, steps=steps)
                                   for row in history.reshape(-1,100)], axis=0)
                result = values.reshape(batch+(steps,))
            else:
                order, coefficients, mean, std, intercept = _ar_parameters(ar)
                memory = ((history[..., -order:]-mean)/std).copy()
                result = np.empty(batch+(steps,), dtype=np.float64)
                for j in range(steps):
                    value = np.sum(memory[..., ::-1]*coefficients, axis=-1) + intercept
                    result[..., j] = value*std+mean
                    memory = np.concatenate((memory[..., 1:], value[..., None]), axis=-1)
            if not np.isfinite(result).all():
                raise ClassicalForecastError("Non-finite " + method + " wind prediction")
    except (FloatingPointError, np.linalg.LinAlgError, RuntimeError) as error:
        if isinstance(error, ClassicalForecastError):
            raise
        raise ClassicalForecastError(method + " forecast failed: " + str(error)) from error
    return result


def forecast(method, current, commands, history_wind, ar=None):
    """Predict (...,9,50,17) with the same fixed NumPy physics integrator.

    current (...,17), commands (...,9,50,4), history_wind (...,100).
    Leading root/origin axes may broadcast. Every candidate receives the same
    causal wind forecast, expanded explicitly on the candidate axis. No future
    recorded feedback commands or privileged wind are accepted by this API.
    Finite physical-boundary violations are retained for the frozen task scorer;
    numerical failure raises, so the caller can preserve its original denominator.
    """
    current = _finite_array(current, "current public state")
    commands = _finite_array(commands, "candidate commands")
    history = _finite_array(history_wind, "completed history")
    if current.ndim < 1 or current.shape[-1] != 17:
        raise ValueError("Current public state must have shape (...,17)")
    if commands.ndim < 3 or commands.shape[-3:] != (9,50,4):
        raise ValueError("Candidate commands must have shape (...,9,50,4)")
    if history.ndim < 1 or history.shape[-1] != 100:
        raise ValueError("History must have shape (...,100)")
    if np.any(commands < 0.) or np.any(commands > 2500.):
        raise ValueError("Issued commands exceed frozen rad/s limits")
    batch = np.broadcast_shapes(current.shape[:-1], commands.shape[:-3], history.shape[:-1])
    public = np.broadcast_to(current, batch+(17,))
    issued = np.broadcast_to(commands, batch+(9,50,4))
    history = np.broadcast_to(history, batch+(100,))
    predicted_wind = wind_forecast(method, history, ar=ar, steps=50)
    winds = np.zeros(batch+(1,50,3), dtype=np.float64)
    winds[..., 0, :, 0] = predicted_wind
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = physics.rollout(public[..., None, :], issued, winds, substeps=1)
        if result.shape != batch+(9,50,17) or not np.isfinite(result).all():
            raise ClassicalForecastError(method + " physics rollout returned invalid values")
    except (FloatingPointError, np.linalg.LinAlgError, RuntimeError) as error:
        if isinstance(error, ClassicalForecastError):
            raise
        raise ClassicalForecastError(method + " physics rollout failed: " + str(error)) from error
    return result
