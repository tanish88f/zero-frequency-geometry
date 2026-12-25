"""Rerun the computations behind the paper and check the numbers it states.

    python reproduce.py          theory, saved results, figures and tables; also the real-data runs if data/prices exists
    python reproduce.py --slow   also the two simulations (several minutes)

The prices are Yahoo Finance data and are not redistributed. data/README.md says how to fetch them. Yahoo revises
adjusted prices, so results from a later download can differ in the last digit; the tolerances below allow for that.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))
from theory import correlation_limits, hedge_gap_bound, horizon_limits, interval, share_bound  # noqa: E402

failed = []


def check(name, got, paper, tol):
    ok = bool(abs(got - paper) <= tol)
    print(f"{'PASS' if ok else 'FAIL'}  {name:<62s} {got:10.4f}   paper: {paper:g}")
    if not ok:
        failed.append(name)


def run(*args):
    print("\nrunning", " ".join(args), flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if subprocess.call([sys.executable, *args], cwd=ROOT, env=env, stdout=subprocess.DEVNULL):
        print("FAIL ", " ".join(args))
        failed.append(" ".join(args))


def load(name):
    return json.loads((RES / name).read_text())


def theory():
    print("\nNumbers that follow from the statements")
    for rho, low, high in ((0.1, 0.11, 0.47), (0.5, -0.66, 0.89)):
        got = correlation_limits(0.3, rho)
        check(f"lowest long-run correlation, r=0.3, rho={rho}", got[0], low, 0.005)
        check(f"highest long-run correlation, r=0.3, rho={rho}", got[1], high, 0.005)
    m, _ = horizon_limits(0.9, 3, 100001)
    z = 0.9 * np.exp(1j * np.linspace(0, np.pi, 100001))
    f = 1 + 4 / 3 * z + 2 / 3 * z**2
    check("smallest 3-day variance ratio, rho=0.9", m, 0.127, 0.0005)
    check("its angle in degrees", np.degrees(np.angle(z[f.real.argmin()])), 124, 0.5)
    check("F_3(-0.9)", 1 - 4 / 3 * 0.9 + 2 / 3 * 0.81, 0.34, 0.005)
    check("long-run over daily variance at most, rho=0.2", interval(0.2)[1], 1.5, 1e-9)
    check("largest correlation of uncorrelated series, rho=0.2", correlation_limits(0.0, 0.2)[1], 0.38, 0.005)
    check("hedge ratio gap per sigma_u/sigma_b, rho=0.1", hedge_gap_bound(0.1, 1.0), 0.2, 0.005)
    phi = 0.5                                            # X_t = X_{t-2}/2 + noise
    check("long-run over daily variance in the two-day example", (1 - phi**2) / (1 - phi) ** 2, 3, 1e-9)
    check("share ceiling for four markets", share_bound(4, 1 - 1e-12), 0.75, 1e-6)


def predictability():
    print("\nPredictability (results/predictability.json)")
    p = load("predictability.json")
    f = p["full_sample"]
    for name, rho, noise in (("equities", 0.33, 0.21), ("credit", 0.32, 0.25), ("rates", 0.31, 0.10),
                             ("volatility", 0.20, 0.13), ("all series", 0.47, 0.40), ("12 components", 0.40, 0.29)):
        check(f"rho, {name}", f[name]["rho"], rho, 0.01)
        check(f"rho with random signs, median, {name}", f[name]["noise_median"], noise, 0.015)
    w = p["one_year_windows"]
    check("rho, one-year windows, median", w["rho_median"], 0.51, 0.01)
    check("rho with random signs, one-year windows", w["noise_median"], 0.46, 0.015)
    check("windows above the 95th percentile of their copies", w["above_noise_q95"], 4, 1)
    check("same-day correlation between markets, median window", w["between_layer_correlation_median"], 0.93, 0.01)
    check("share bound at the median window", w["share_bound_median"], 0.747, 0.003)


def planned_test(folder):
    print("\nThe planned test (registration/)")
    old = json.loads((folder / "results.json").read_text())
    check("R^2 of the long-run share on same-day statistics", old["test1_nonvacuous"]["R2_offmassS_on_controls"], 0.72, 0.01)
    calm = old["test2_calm_FP"]
    for k, v in enumerate((2, 51, 0)):
        check(f"calm false alarms, period {k + 1} (%)", 100 * calm["per_window"][k], v, 2)
    check("calm false alarms, mean (%)", 100 * calm["mean"], 17, 2)
    s = pd.read_csv(folder / "series.csv", index_col=0, parse_dates=True)
    high = old["thresholds"]["HS_high_95"]
    crises = ("2008-09-15", "2018-02-05", "2020-02-20", "2022-06-13")
    alarms = sum(bool((s.HS.loc[d - pd.Timedelta(days=120):d - pd.Timedelta(days=5)] > high).any())
                 for d in map(pd.Timestamp, crises))
    check("crises with an alarm in the four months before", alarms, 0, 0)


def shuffled():
    print("\nThe planned rules on shuffled data (results/registered_checks.json)")
    r = load("registered_checks.json")
    check("R^2 without the mis-measured control", r["real_daily_windows"]["r2"], 0.69, 0.01)
    check("R^2, windows every five days", r["real_same_step"]["r2"], 0.68, 0.01)
    check("residual, windows every five days", r["real_same_step"]["residual_sd"], 0.015, 0.001)
    check("false alarms, windows every five days (%)", 100 * r["real_same_step"]["false_alarm_mean"], 18, 2)
    check("shuffled: median false alarms (%)", 100 * r["shuffled_percentiles_5_50_95"]["false_alarm_mean"][1], 14, 2)
    check("shuffled: passes the first rule (%)", 100 * r["shuffled_passes_first_test"], 87, 2)
    check("shuffled: fails the second rule (%)", 100 * r["shuffled_fails_false_alarm_rule"], 67, 3)
    check("shuffled: false alarms at least the real rate (%)", 100 * r["shuffled_false_alarm_at_least_real"], 45, 3)
    v = r["planned_code_volatility_control"]
    check("planned code: coefficient of the mis-measured control, in 1e8", v["coefficient"] / 1e8, -3, 0.5)
    check("planned code: R^2 added by that control", v["r2"] - v["r2_without"], 0.03, 0.005)


def sign_flips():
    print("\nThe sign-flip test (results/coupling_test.json)")
    c = load("coupling_test.json")["main"]
    check("long-run minus same-day share", c["excess"], 0.037, 0.002)
    check("mean from noise", c["noise"], 0.028, 0.002)
    check("noise, 2.5th percentile", c["noise_low"], 0.008, 0.002)
    check("noise, 97.5th percentile", c["noise_high"], 0.048, 0.003)
    check("p-value", c["p"], 0.19, 0.02)
    check("windows with p below 0.05", c["windows_below_0.05"], 1, 0)
    pairs = pd.read_csv(RES / "pairs.csv").set_index("pair")
    check("credit-rates, adjusted p", pairs.p_holm["credit-rates"], 0.03, 0.01)
    lead = pd.read_csv(RES / "lead_lag.csv")
    check("next-day correlations significant after adjustment", int((lead.p_holm < 0.05).sum()), 0, 0)


def simulations():
    print("\nSimulations and planted link (results/)")
    sim = load("simulation.json")
    size = [r for r in sim["test"] if r["a"] == 0 and r["volatility"].startswith("clustered")][0]
    check("rejections with no link, clustered volatility (%)", 100 * size["reject_5pct"], 5, 1)
    check("same-day share from noise", sim["noise_floor"]["same_day"], 0.033, 0.001)
    check("long-run share from noise", sim["noise_floor"]["long_run"], 0.094, 0.001)
    q = 106 / 252
    check("first-order formula, same day", q / (12 + q), 0.034, 0.0005)
    check("first-order formula, long run", 3 * q / (12 + 3 * q), 0.095, 0.0005)
    planted = {r["a"]: r for r in load("planted_link.json")["test"]}
    for a, excess, rate in ((0.4, 0.042, 96), (0.3, 0.023, 68), (0.15, 0.007, 20)):
        check(f"planted link of predictability {a}: true difference", planted[a]["true_excess"], excess, 0.001)
        check(f"planted link of predictability {a}: rejected (%)", 100 * planted[a]["reject_5pct"], rate, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slow", action="store_true", help="also rerun the simulations")
    args = ap.parse_args()
    prices = (ROOT / "data" / "prices" / "panel.csv").exists()
    theory()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if prices:
            run("analysis/predictability.py")
            run("analysis/coupling_test.py")
            run("analysis/registered_checks.py")
            run("registration/registered_test.py", "--data", "data/prices", "--out", str(folder))
            for pattern, name in (("*_results.json", "results.json"), ("*_series.csv", "series.csv")):
                (folder / name).write_bytes(next(folder.glob(pattern)).read_bytes())
        else:
            print("\nNo prices in data/prices: the real-data runs are skipped and their saved results are checked."
                  "\nTo rerun them: pip install yfinance && python data/fetch_prices.py --out data/prices")
            (folder / "results.json").write_bytes((ROOT / "registration" / "registered_results.json").read_bytes())
            (folder / "series.csv").write_bytes((RES / "registered_series.csv").read_bytes())
        if args.slow:
            run("analysis/simulation.py")
            if prices:
                run("analysis/planted_link.py")
        predictability()
        planned_test(folder)
    shuffled()
    sign_flips()
    simulations()
    run("plots.py")
    print(f"\n{'all checks passed' if not failed else str(len(failed)) + ' checks FAILED'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
