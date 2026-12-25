import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis"), str(ROOT / "registration")]
import registered_test as reg  # noqa: E402
from coupling_test import holm  # noqa: E402
from longrun import LAYERS, covariances, excess, factors, off_mask, off_mass, sign_flip_test, statistics, windows  # noqa: E402
from theory import matched_var  # noqa: E402

SIZES = list(LAYERS.values())
MASK, N = off_mask(SIZES), sum(SIZES)
RES = ROOT / "results"
load = lambda n: json.loads((RES / n).read_text())


def spd(rng, n, floor=0.05):
    M = rng.standard_normal((n, n))
    return M @ M.T + floor * np.eye(n)


def test_long_run_covariance_is_the_sum_of_autocovariances():
    rng = np.random.default_rng(1)
    G, S = spd(rng, 4, 0.5), spd(rng, 4, 0.5)
    A, _ = matched_var(G, S)
    total, term = G.copy(), G
    for _ in range(4000):
        term = A @ term
        total += term + term.T
    assert total == pytest.approx(S, rel=1e-6)


def test_corollary_range():
    rng = np.random.default_rng(2)
    assert max(off_mass(spd(rng, N, 0), MASK) for _ in range(300)) <= 0.75
    v = np.concatenate([np.full(k, 1 / np.sqrt(4 * k)) for k in SIZES])
    share = [off_mass((1 - l) * np.eye(N) + l * N * np.outer(v, v), MASK) for l in np.linspace(0, 1, 50)]
    assert share[0] == 0 and share[-1] == pytest.approx(0.75) and np.all(np.diff(share) > 0)


def panel(seed=3, T=700):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, 19)) + 0.6 * rng.standard_normal((T, 1))
    X[1:] += 0.2 * X[:-1]
    labels = np.repeat(list("ECRV"), [8, 4, 4, 3])
    return X, labels, [np.where(labels == L)[0] for L in "ECRV"]


def test_agrees_with_the_original_code():
    X, labels, columns = panel()
    dates = pd.bdate_range("2010-01-01", periods=len(X))
    names = [f"s{i}" for i in range(X.shape[1])]
    old = reg.rolling(pd.DataFrame(X, dates, names), dict(zip(names, labels)), 0.01)
    new = statistics(factors(windows(X, np.arange(252, len(X))), columns, SIZES), MASK)
    for a, b in (("offmass_S", "off_S"), ("offmass_G", "off_G"), ("avg_corr", "avg_corr"), ("PC1_share", "pc1")):
        assert new[b] == pytest.approx(old[a].to_numpy(), abs=1e-7)
    assert old.realized_vol.to_numpy() == pytest.approx(1, abs=1e-7)      # one, up to the constant in the standardization


def test_sign_flips_leave_the_same_day_alone():
    X, _, columns = panel()
    s = np.random.default_rng(4).choice([-1.0, 1.0], size=(len(X), 1))
    ends = np.array([252, 504])
    F, H = (factors(windows(Z, ends), columns, SIZES, centre=False) for Z in (X, X * s))
    G, Gs = covariances(F, centre=False)[0], covariances(H, centre=False)[0]
    assert off_mass(G, MASK) == pytest.approx(off_mass(Gs, MASK), rel=1e-9)
    assert np.abs(G) == pytest.approx(np.abs(Gs), abs=1e-9)
    assert excess(F, MASK) != pytest.approx(excess(H, MASK), abs=1e-4)


def test_planted_link_is_found():
    rng = np.random.default_rng(5)
    v = np.concatenate([np.full(k, 1 / np.sqrt(4 * k)) for k in SIZES])
    A, omega = matched_var(np.eye(N), np.eye(N) + 3 * np.outer(v, v))
    e, x = rng.standard_normal((6 * 252, N)) @ np.linalg.cholesky(omega).T, np.zeros((6 * 252, N))
    for t in range(1, len(x)):
        x[t] = A @ x[t - 1] + e[t]
    assert sign_flip_test(x.reshape(6, 252, N), MASK, 99)[2] == 0.01


def test_noise_floor():
    G, S, _ = covariances(np.random.default_rng(6).standard_normal((3000, 252, N)), ridge=0.0)
    q = MASK.sum() / 252
    assert off_mass(G, MASK).mean() == pytest.approx(q / (N + q), abs=0.002)
    assert off_mass(S, MASK).mean() == pytest.approx(3 * q / (N + 3 * q), abs=0.004)


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_saved_results_support_the_paper():
    old = json.loads((ROOT / "registration" / "registered_results.json").read_text())
    s = pd.read_csv(RES / "registered_series.csv", index_col=0, parse_dates=True)
    high = old["thresholds"]["HS_high_95"]
    calm = [(s.HS.loc[a:b] > high).mean() for a, b in reg.CALM_HOLD]
    assert calm == pytest.approx(old["test2_calm_FP"]["per_window"], abs=0.003)
    assert old["go_nogo"]["decision"] == "RED"
    for day in reg.CRISES.values():
        d = pd.Timestamp(day)
        assert not (s.HS.loc[d - pd.Timedelta(days=120):d - pd.Timedelta(days=5)] > high).any()
    c, win = load("coupling_test.json")["main"], pd.read_csv(RES / "windows.csv")
    assert len(win) == c["windows"] == 18
    assert win.excess.mean() == pytest.approx(c["excess"], abs=1e-4)
    assert win.noise_mean.mean() == pytest.approx(c["noise"], abs=1e-4)
    draws = pd.read_csv(RES / "shuffled_draws.csv")
    r = load("registered_checks.json")
    assert (draws.false_alarm_mean >= 0.05).mean() == pytest.approx(r["shuffled_fails_false_alarm_rule"], abs=0.002)
    assert (draws.r2 < 0.9).mean() == pytest.approx(r["shuffled_passes_first_test"], abs=0.002)


def test_numbers_quoted_in_the_paper():
    tex = re.sub(r"\s+", " ", (ROOT / "paper" / "main.tex").read_text(encoding="utf-8"))
    c, r, sim = load("coupling_test.json")["main"], load("registered_checks.json"), load("simulation.json")
    pct = lambda v: f"{100 * v:.0f}\\%"
    assert f"between markets of {c['excess']:.3f}, of which noise alone explains {c['noise']:.3f} ($p={c['p']:.2f}$)" in tex
    assert f"with 95\\% of them between {c['noise_low']:.3f} and {c['noise_high']:.3f}" in tex
    assert f"pass the first one {pct(r['shuffled_passes_first_test'])}" in tex
    assert f"fail the second one {pct(r['shuffled_fails_false_alarm_rule'])}" in tex
    assert f"real one or more in {pct(r['shuffled_false_alarm_at_least_real'])}" in tex
    f = sim["noise_floor"]
    assert f"Simulation gives ${f['same_day']:.3f}$ and ${f['long_run']:.3f}$" in tex
    p = {x["a"]: x for x in load("planted_link.json")["test"]}
    assert (f"{p[0.4]['true_excess']:.3f} in {pct(p[0.4]['reject_5pct'])} of samples, {p[0.3]['true_excess']:.3f} in "
            f"{pct(p[0.3]['reject_5pct'])}, and {p[0.15]['true_excess']:.3f} in only {pct(p[0.15]['reject_5pct'])}") in tex
    q = load("predictability.json")
    f, w = q["full_sample"], q["one_year_windows"]
    assert f"$\\hat\\rho={f['12 components']['rho']:.2f}$ against a median of ${f['12 components']['noise_median']:.2f}$" in tex
    assert f"the 25 series ${f['all series']['rho']:.2f}$ against ${f['all series']['noise_median']:.2f}$" in tex
    assert f"the median estimate is ${w['rho_median']:.2f}$, noise alone gives ${w['noise_median']:.2f}$" in tex
    assert f"and {w['above_noise_q95']} of {w['windows']} windows" in tex
    assert f"already correlated at ${w['between_layer_correlation_median']:.2f}$" in tex
    assert f"the bound, ${w['share_bound_median']:.3f}$" in tex
