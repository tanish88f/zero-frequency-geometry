"""Size and power of the sign-flip test, and the noise floor, on simulated data. Needs no market data."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from longrun import LAYERS, WINDOW, covariances, off_mass, off_mask, sign_flip_test
from theory import matched_var

SIZES = list(LAYERS.values())
N, MASK, WINDOWS, SEED = sum(SIZES), off_mask(SIZES), 18, 20261222
V = np.concatenate([np.full(k, 1 / np.sqrt(4 * k)) for k in SIZES])       # one direction shared equally by the layers
Q = np.full((N, N), 0.25) * MASK + np.eye(N)                              # same-day covariance, moderate cross-layer


def simulate(rng, a, garch):
    """18 years of 12 factors. `a` is the persistence of the shared direction; the same-day covariance never changes."""
    w, U = np.linalg.eigh(Q)
    h = U * np.sqrt(w) @ U.T
    A, omega = matched_var(Q, h @ (np.eye(N) + 2 * a / (1 - a) * np.outer(V, V)) @ h)
    T, burn = WINDOWS * WINDOW, 300
    e = rng.standard_normal((T + burn, N))
    if garch:   # common volatility that clusters and rises after losses in the first factor, with fat tails
        e *= np.sqrt(4 / rng.chisquare(6, size=(T + burn, 1)))
        s2, L = 1.0, np.linalg.cholesky(omega)
        x, out = np.zeros(N), np.empty((T + burn, N))
        for t in range(T + burn):
            shock = np.sqrt(s2) * L @ e[t]
            s2 = 0.03 + 0.03 * s2 * e[t, 0] ** 2 + 0.10 * s2 * e[t, 0] ** 2 * (e[t, 0] < 0) + 0.89 * s2
            x = out[t] = A @ x + shock
    else:
        shocks, x, out = e @ np.linalg.cholesky(omega).T, np.zeros(N), np.empty((T + burn, N))
        for t in range(T + burn):
            x = out[t] = A @ x + shocks[t]
    return out[burn:].reshape(WINDOWS, WINDOW, N)


def job(args):
    a, garch, reps, seed = args
    rng = np.random.default_rng(seed)
    p = [sign_flip_test(simulate(rng, a, garch), MASK, 99, int(rng.integers(2 ** 31)))[2] for _ in range(reps)]
    return a, garch, p


def main():
    cases, parts = [(0.0, False), (0.0, True), (0.05, True), (0.1, True), (0.15, True), (0.2, True)], 4
    jobs = [(a, g, (400 if a == 0 else 200) // parts, [SEED, i, k]) for i, (a, g) in enumerate(cases) for k in range(parts)]
    got = {}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "1"))) as ex:
        for a, g, p in ex.map(job, jobs):
            got.setdefault((a, g), []).extend(p)
    w, U = np.linalg.eigh(Q)
    h = U * np.sqrt(w) @ U.T
    rows = []
    for (a, g), p in got.items():
        S = h @ (np.eye(N) + 2 * a / (1 - a) * np.outer(V, V)) @ h
        rows.append({"a": a, "volatility": "clustered, asymmetric, fat-tailed" if g else "constant, Gaussian",
                     "true_excess": round(float(off_mass(S, MASK) - off_mass(Q, MASK)), 4),
                     "reject_5pct": round(float(np.mean(np.array(p) <= 0.05)), 4), "replications": len(p)})
    # noise floor: independent days and independent factors, so both shares are zero in truth
    rng = np.random.default_rng(SEED)
    G, S, _ = covariances(rng.standard_normal((20000, WINDOW, N)), ridge=0.0)
    q = MASK.sum() / WINDOW
    floor = {"same_day": round(float(off_mass(G, MASK).mean()), 4), "long_run": round(float(off_mass(S, MASK).mean()), 4),
             "formula_same_day": round(q / (N + q), 4), "formula_long_run": round(3 * q / (N + 3 * q), 4)}
    out = {"seed": SEED, "sign_flips": 99, "test": rows, "noise_floor": floor}
    (ROOT / "results" / "simulation.json").write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
