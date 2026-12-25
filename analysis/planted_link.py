"""Power on real returns. Random signs remove any serial correlation from the real factors, then a known long-run link is
planted without changing the model's same-day covariance of any window (Theorem 1). How often does the test find it?"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from market_data import RESULTS, load
sys.path.insert(0, str(RESULTS.parent))
from longrun import LAYERS, WINDOW, factors, off_mass, off_mask, sign_flip_test, windows
from theory import matched_var

SEED, REPS, FLIPS, PARTS = 20261222, 200, 99, 4
SIZES = list(LAYERS.values())
N, MASK = sum(SIZES), off_mask(SIZES)
V = np.concatenate([np.full(k, 1 / np.sqrt(4 * k)) for k in SIZES])


def root(M):
    w, U = np.linalg.eigh(M)
    return U * np.sqrt(np.clip(w, 0, None)) @ U.T, U / np.sqrt(np.clip(w, 1e-10, None)) @ U.T


def job(args):
    a, part = args
    P, _, columns = load()
    X = P.to_numpy()
    F = factors(windows(X, np.arange(len(X), WINDOW - 1, -WINDOW)[::-1]), columns, SIZES, centre=False)
    rng, model, truth = np.random.default_rng([SEED, part, int(1000 * a)]), [], []
    for f in F:
        G = f.T @ f / WINDOW
        h, hi = root(G)
        S = h @ (np.eye(N) + 2 * a / (1 - a) * np.outer(V, V)) @ h
        A, omega = matched_var(G, S)
        model.append((A, root(omega)[0] @ hi))
        truth.append(off_mass(S, MASK) - off_mass(G, MASK))
    A, M = np.stack([m[0] for m in model]), np.stack([m[1] for m in model])
    p = []
    for _ in range(REPS // PARTS):
        e = np.einsum("nij,ntj->nti", M, F * rng.choice([-1.0, 1.0], size=F.shape[:2] + (1,)))
        e = np.concatenate([e[:, rng.integers(0, WINDOW, 50)], e], 1)     # 50 days to reach stationarity
        x = np.zeros_like(e)
        for t in range(1, e.shape[1]):
            x[:, t] = np.einsum("nij,nj->ni", A, x[:, t - 1]) + e[:, t]
        p.append(sign_flip_test(x[:, 50:], MASK, FLIPS, int(rng.integers(2 ** 31)))[2])
    return a, float(np.mean(truth)), p


def main():
    got = {}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "1"))) as ex:
        for a, t, p in ex.map(job, [(a, k) for a in (0.0, 0.15, 0.3, 0.4, 0.5) for k in range(PARTS)]):
            got.setdefault(a, (t, []))[1].extend(p)
    rows = [{"a": a, "true_excess": round(t, 4), "reject_5pct": round(float(np.mean(np.array(p) <= 0.05)), 4), "replications": len(p)}
            for a, (t, p) in got.items()]
    (RESULTS / "planted_link.json").write_text(json.dumps({"seed": SEED, "sign_flips": FLIPS, "test": rows}, indent=2) + "\n", newline="\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
