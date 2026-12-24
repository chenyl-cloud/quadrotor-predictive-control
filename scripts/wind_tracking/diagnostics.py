"""Post hoc summaries of sealed traces. The code never advances a plant or calls a controller."""
import argparse
import numpy as np

from sources import A0, A4, AR, NOM, PREP, RAW, ROOT, HERE, data, dump, rows, verify_sources


def paired(diag, roots, left, right, field):
    values = np.array([[float(diag[r, m][field]) for m in (left, right)] for r in roots])
    diff = values[:, 0] - values[:, 1]
    means = values.mean(axis=0)
    return dict(n=len(diff), left_mean=float(means[0]), right_mean=float(means[1]),
                mean_difference=float(diff.mean()), percent_of_right_mean=float(100*(means[0]/means[1]-1)),
                mean_root_percent=float(100*np.mean(diff/values[:, 1])),
                lower=int((diff < 0).sum()), equal=int((diff == 0).sum()), higher=int((diff > 0).sum()))


def pose_summary(root, role):
    with np.load(ROOT / RAW / root / (role + ".npz"), allow_pickle=False) as packet:
        # Right endpoints of the 1,000 scored 10-ms slots, after 500 initial 2-ms steps.
        state = packet["states"][504::5]
    assert len(state) == 1000
    qx, qy, qz, qw = state[:, 6:10].T
    pitch = np.arcsin(np.clip(2*(qw*qy-qz*qx), -1, 1))
    return dict(last_second_signed_z_mm=float(1000*np.mean(state[-100:, 2]-1.0)),
                pitch_rms_deg=float(np.rad2deg(np.sqrt(np.mean(pitch**2)))))


def signed_nominal(root, levels):
    with np.load(ROOT / RAW / root / (NOM + ".npz"), allow_pickle=False) as packet:
        decisions = packet["decisions"]
        k, choice, halves = decisions[:, [0, 1, 3]].astype(int).T
        np.testing.assert_array_equal(k, np.arange(100, 1100, 10))
        negative_wind = -packet["wind_estimates"][k-1]
        amplitude = levels[choice] / (2.0**halves)
    return negative_wind, amplitude


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def summarize():
    diag = {(r["root"], r["role"]):r for r in rows(f"{A4}/DIAGNOSTICS.csv")}
    roots = sorted({root for root, _ in diag})
    assert len(diag) == 192 and len(roots) == 48
    comparison = {}
    for left, right in ((AR, "fixed"), (AR, "dob"), (NOM, "dob")):
        comparison[f"{left}-{right}"] = {f:paired(diag, roots, left, right, f)
                                          for f in ("J_total", "J_pos_x", "rmse_x_m")}
    exceptions = {}
    fields = ("J_pos_x", "J_pos_y", "J_pos_z", "J_act", "J_vel", "J_terminal",
              "J_stage_cap", "J_failure_fill", "J_penalty")
    levels = np.array(data(f"{PREP}/design.json")["policy"]["candidate_acceleration_levels_m_s2"])
    signals = {}
    for root in roots:
        fixed, policy = diag[root, "fixed"], diag[root, AR]
        if float(policy["J_total"]) > float(fixed["J_total"]):
            delta = {f:float(policy[f])-float(fixed[f]) for f in (*fields, "J_total", "J_act_at_100ms_boundaries")}
            np.testing.assert_allclose(sum(delta[f] for f in fields), delta["J_total"], atol=1e-12, rtol=0)
            exceptions[root] = dict(difference=delta, boundary_fraction_of_action_increment=(
                delta["J_act_at_100ms_boundaries"]/delta["J_act"]),
                fixed_pose=pose_summary(root, "fixed"), ar4_pose=pose_summary(root, AR))
        signals[root] = signed_nominal(root, levels)
    correlations = {}
    for name, subset in (("all", roots), *((str(t), [r for r in roots if float(diag[r,NOM]["target_tau"])==t])
                                         for t in (0.25, 0.5))):
        wind, amplitude = [np.concatenate([signals[r][i] for r in subset]) for i in (0, 1)]
        active = amplitude != 0
        correlations[name] = dict(roots=len(subset), requests=len(wind), nonzero=int(active.sum()),
            pooled_including_zero=pearson(wind, amplitude), pooled_nonzero=pearson(wind[active], amplitude[active]),
            per_root={r:pearson(*signals[r]) for r in subset})
    prep = data(f"{PREP}/parameters.json")["checks"]
    from uavpc.dynamics.physics import MASS
    source_gain = data(f"{A0}/replay.json")["baselines"]["hover_force_per_m_s_N"] / MASS
    external_gain = -prep["body_linear_drag_N_per_m_s"][0][0] / prep["mass_kg"]
    return dict(scope="post hoc descriptive, archived observations only", pairs=comparison,
                higher_total_roots=exceptions, nominal_pulse_vs_negative_last_public_wind=correlations,
                level_hover_acceleration_per_unit_wind=dict(rotorpy=source_gain, crazyflow=external_gain,
                    ratio=external_gain/source_gain), largest_once_halved_level=float(max(levels)/2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", required=True)
    parser.parse_args()
    verify_sources()
    if dump(summarize()) != (ROOT / "crazyflow/diagnostics.json").read_bytes():
        raise ValueError("Descriptive evidence differs from the archived calculation")
    print("Crazyflow post hoc summaries verified")
