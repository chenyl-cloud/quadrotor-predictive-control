"""Candidate selection and decision quality metrics.

Actions use exact minimum predicted task cost, with the first canonical index
for exact machine ties. TIE_EPSILON is an evaluation tolerance, never a rule
to replace a lower-cost action by the center. All-invalid predictions retain
the original group. Infinite cost/regret values are computational failure
sentinels, never claims that an unselected action incurred an observed cost.
Availability flags must be carried into reports; unavailable costs are null
with NO_ACTION_FAILURE and a retained denominator, never silently averaged.
"""
import numpy as np
TIE_EPSILON = .001  # Temporal evaluation tolerance. Selection uses the exact minimizer.


def choose_cost(cost):
    value = np.asarray(cost, dtype=np.float64)
    if value.ndim < 1 or value.shape[-1] != 9:
        raise ValueError("Nine canonical candidate costs required")
    valid = np.isfinite(value)
    safe = np.where(valid, value, np.inf)
    selected = np.argmin(safe, axis=-1)
    available = np.any(valid, axis=-1)
    return np.where(available, selected, -1).astype(np.int64)


def compare_costs(predicted, truth, tie_epsilon=TIE_EPSILON):
    predicted, truth = np.asarray(predicted, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if predicted.shape != truth.shape or predicted.ndim < 1 or predicted.shape[-1] != 9:
        raise ValueError("Matching (...,9) predicted and true costs required")
    if not np.isfinite(tie_epsilon) or tie_epsilon < 0:
        raise ValueError("Finite nonnegative evaluation tolerance required")
    pred_valid, true_valid = np.isfinite(predicted), np.isfinite(truth)
    pred = np.where(pred_valid, predicted, np.inf)
    true = np.where(true_valid, truth, np.inf)
    selected = choose_cost(pred)
    best_index = choose_cost(true)
    group_ok = (selected >= 0) & (best_index >= 0)
    index = np.maximum(selected, 0)[..., None]
    chosen_true = np.take_along_axis(true, index, axis=-1)[..., 0]
    chosen_pred = np.take_along_axis(pred, index, axis=-1)[..., 0]
    chosen_true = np.where(group_ok, chosen_true, np.inf)
    chosen_pred = np.where(selected >= 0, chosen_pred, np.inf)
    ordered = np.sort(true, axis=-1)
    best = ordered[..., 0]
    regret = np.full(best.shape, np.inf)
    valid_regret = group_ok & np.isfinite(chosen_true) & np.isfinite(best)
    np.subtract(chosen_true, best, out=regret, where=valid_regret)
    # Negative regret would expose an indexing/scoring error; do not clip it.
    if np.any(regret < 0):
        raise AssertionError("Chosen true cost cannot be lower than its minimum")
    gap = np.full(best.shape, np.inf)
    np.subtract(ordered[..., 1], best, out=gap, where=np.isfinite(ordered[..., 1]))
    near_set = true_valid & (true <= best[..., None] + tie_epsilon)
    pred_min = np.min(pred, axis=-1)
    pred_near_set = pred_valid & (pred <= pred_min[..., None] + tie_epsilon)
    finite_max = np.max(np.where(true_valid, true, -np.inf), axis=-1)
    cost_range = np.full(best.shape, np.inf)
    np.subtract(finite_max, best, out=cost_range, where=best_index >= 0)
    left, right = np.triu_indices(9, 1)
    pair_true_valid = true_valid[..., left] & true_valid[..., right]
    pair_pred_valid = pred_valid[..., left] & pred_valid[..., right]
    # Original arrays are allowed to contain NaN/Inf. Calculate differences
    # with masked subtraction so invalid pairs never create a NaN statistic.
    td = np.zeros(predicted.shape[:-1] + (36,), dtype=float)
    pd = np.zeros_like(td)
    np.subtract(truth[..., left], truth[..., right], out=td, where=pair_true_valid)
    np.subtract(predicted[..., left], predicted[..., right], out=pd, where=pair_pred_valid)
    non_tie = pair_true_valid & (np.abs(td) > tie_epsilon)
    correct = non_tie & pair_pred_valid & (np.sign(td) == np.sign(pd))
    return {
        "selected_index": selected, "posthoc_true_minimum_index": best_index,
        "selected_true_cost": chosen_true, "selected_predicted_cost": chosen_pred,
        "selected_cost_available": valid_regret,
        "regret_available": valid_regret,
        "posthoc_minimum_true_cost": best, "posthoc_regret": regret,
        "true_best_second_gap": gap,
        "near_tie_best_second": np.isfinite(best) & (gap <= tie_epsilon),
        "true_near_minimum_count": near_set.sum(axis=-1),
        "predicted_near_minimum_count": pred_near_set.sum(axis=-1),
        "true_finite_candidate_cost_range": cost_range,
        "exact_canonical_index_agreement": group_ok & (selected == best_index),
        "exact_value_optimal": valid_regret & (regret == 0.),
        "tolerance_action_agreement": valid_regret & (regret <= tie_epsilon),
        "truth_non_tie_pair_count": non_tie.sum(axis=-1),
        "correct_non_tie_pair_count": correct.sum(axis=-1),
        "invalid_predicted_candidate_count": (~pred_valid).sum(axis=-1),
        "invalid_true_candidate_count": (~true_valid).sum(axis=-1),
        "all_predicted_candidates_invalid": selected < 0,
        "all_true_candidates_invalid": best_index < 0,
    }
