"""What the registered test reports when nothing is there to find.

The order of the days is shuffled. That keeps every day's cross-section and removes all serial dependence and
every change of regime, so long-run and same-day covariance are equal in truth. The registered pass marks are
then applied, with windows every 5 days to save time.
"""
import importlib.util
import json

import numpy as np

from market_data import CALIBRATION, CALM, PRICES, RESULTS, ROOT, load
import sys
sys.path.insert(0, str(RESULTS.parent))
from longrun import LAYERS, WINDOW, factors, off_mask, statistics, windows

STEP, DRAWS, SEED = 5, 1000, 20261222
SIZES = list(LAYERS.values())
MASK = off_mask(SIZES)


def volatility_control():
    """Coefficient the planned code gave its mis-measured volatility control in the calm fit, and the R^2 it added."""
    sys.dont_write_bytecode = True                                        # leave registration/ as it is
    spec = importlib.util.spec_from_file_location("registered_test", ROOT / "registration" / "registered_test.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    panel, col2layer, controls, _ = old.load_real(str(PRICES))
    calm = slice(*old.CALM_CALIB)
    ridge = old.select_ridge_on_calm(panel.loc[calm], col2layer, old.BASE_CTRL_COLS, controls)[0]
    R = old.rolling(panel.loc["2011-06-01":calm.stop], col2layer, ridge)  # history for the 2013 windows
    cols = old.BASE_CTRL_COLS + old.attach_optional_controls(R, controls)
    fit = old.finite_regression_frame(R.loc[calm], "offmass_S", cols)
    y = fit["offmass_S"].to_numpy()
    _, r2, beta = old.ols_fit(y, fit[cols].to_numpy())
    r2_without = old.ols_fit(y, fit[[c for c in cols if c != "realized_vol"]].to_numpy())[1]
    return {"coefficient": float(f"{beta[1 + cols.index('realized_vol')]:.3g}"),
            "r2": round(r2, 4), "r2_without": round(r2_without, 4)}


def main():
    P, C, columns = load()
    X, dates = P.to_numpy(), P.index
    ends = np.arange(WINDOW, len(X))

    def segment(a, b, step):
        return ends[(dates[ends] >= a) & (dates[ends] <= b)][::step]

    def evaluate(X, step):
        f = lambda e: statistics(factors(windows(X, e), columns, SIZES), MASK)
        cal = segment(*CALIBRATION, step)
        s = f(cal)
        D = np.column_stack([np.ones(len(cal)), s["off_G"], s["avg_corr"], s["pc1"], C.to_numpy()[cal]])
        ok = np.isfinite(D).all(1)
        r = s["off_S"][ok] - D[ok] @ np.linalg.lstsq(D[ok], s["off_S"][ok], rcond=None)[0]
        z = lambda q: ((q["off_S"] - s["off_S"].mean()) / s["off_S"].std(ddof=1)
                       - (q["off_G"] - s["off_G"].mean()) / s["off_G"].std(ddof=1))
        high = np.percentile(z(s), 95)
        alarms = [float((z(f(segment(*c, step))) > high).mean()) for c in CALM]
        return [1 - r.var() / s["off_S"][ok].var(), r.std(), float(np.mean(alarms)), *alarms]

    names = ["r2", "residual_sd", "false_alarm_mean", "false_alarm_1", "false_alarm_2", "false_alarm_3"]
    rng = np.random.default_rng(SEED)
    null = np.array([evaluate(X[rng.permutation(len(X))], STEP) for _ in range(DRAWS)])
    out = {
        "step_days": STEP, "draws": DRAWS, "seed": SEED,
        "real_daily_windows": dict(zip(names, np.round(evaluate(X, 1), 4).tolist())),
        "real_same_step": dict(zip(names, np.round(evaluate(X, STEP), 4).tolist())),
        "shuffled_percentiles_5_50_95": {n: np.round(np.percentile(null[:, i], [5, 50, 95]), 4).tolist()
                                         for i, n in enumerate(names)},
        "shuffled_passes_first_test": round(float((null[:, 0] < 0.9).mean()), 3),
        "shuffled_fails_false_alarm_rule": round(float((null[:, 2] >= 0.05).mean()), 3),
        "shuffled_false_alarm_at_least_real": round(float((null[:, 2] >= evaluate(X, STEP)[2]).mean()), 3),
        "planned_code_volatility_control": volatility_control(),
    }
    (RESULTS / "registered_checks.json").write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    np.savetxt(RESULTS / "shuffled_draws.csv", null[:, :3], delimiter=",", fmt="%.5f", header=",".join(names[:3]), comments="")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
