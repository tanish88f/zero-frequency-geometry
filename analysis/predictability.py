"""How predictable is each day from the day before? Post hoc, on the paper's panel.

The predictability rho is the largest canonical correlation between yesterday's and today's vector: the square root
of the largest R-squared with which any portfolio's daily move can be predicted from the previous day. Theorem 1
bounds the long run by it. Sample values are biased upward when there are many series, so each one is set against
copies in which whole days have their sign flipped, which removes every serial correlation.

Writes results/predictability.json. Run: python analysis/predictability.py   (needs the prices; a few seconds)
"""
import json
import sys

import numpy as np

from market_data import RESULTS, load
sys.path.insert(0, str(RESULTS.parent))
from longrun import LAYERS, WINDOW, factors, off_mass, off_mask, windows  # noqa: E402
from theory import predictability, share_bound  # noqa: E402

DRAWS, SEED = 999, 20261222
SIZES, NAMES = list(LAYERS.values()), ["equities", "credit", "rates", "volatility"]


def against_flips(X, rng):
    """rho of the demeaned sample and of DRAWS sign-flipped copies of it."""
    X = X - X.mean(0)
    signs = (rng.choice([-1.0, 1.0], size=(len(X), 1)) for _ in range(DRAWS))
    return predictability(X), np.array([predictability(s * X) for s in signs])


def layer_correlation(w, a, b):
    """Largest same-day canonical correlation between layers a and b of one window."""
    ends = np.cumsum([0] + SIZES)
    qa = np.linalg.qr(w[:, ends[a]:ends[a + 1]] - w[:, ends[a]:ends[a + 1]].mean(0))[0]
    qb = np.linalg.qr(w[:, ends[b]:ends[b + 1]] - w[:, ends[b]:ends[b + 1]].mean(0))[0]
    return float(np.linalg.norm(qa.T @ qb, 2))


def summary(rho, noise, series, days):
    return {"series": series, "days": days, "rho": round(float(rho), 4), "noise_median": round(float(np.median(noise)), 4),
            "noise_q95": round(float(np.percentile(noise, 95)), 4),
            "p": round(float((1 + (noise >= rho).sum()) / (len(noise) + 1)), 4)}


def main():
    P, _, columns = load()
    X, rng = P.to_numpy(), np.random.default_rng(SEED)
    out = {"draws": DRAWS, "seed": SEED, "full_sample": {}}
    for name, cols in zip(NAMES + ["all series"], list(columns) + [np.arange(X.shape[1])]):
        rho, noise = against_flips(X[:, cols], rng)
        out["full_sample"][name] = summary(rho, noise, len(cols), len(X))
    F = factors(X[None], columns, SIZES)[0]
    rho, noise = against_flips(F, rng)
    out["full_sample"]["12 components"] = summary(rho, noise, F.shape[1], len(F))

    ends = np.arange(len(X), WINDOW - 1, -WINDOW)[::-1]
    W = factors(windows(X, ends), columns, SIZES)
    got = [against_flips(w, rng) for w in W]
    mask, same, layer = off_mask(SIZES), [], []
    for w in W:
        G = np.corrcoef(w, rowvar=False)
        same.append(off_mass(G, mask))
        layer.append(max(layer_correlation(w, a, b) for a in range(4) for b in range(a + 1, 4)))
    r0 = float(np.median(layer))
    bounds = [share_bound(4, r, c) for (r, _), c in zip(got, layer)]
    out["one_year_windows"] = {
        "same_day_share_median": round(float(np.median(same)), 4),
        "between_layer_correlation_median": round(r0, 4),
        "share_bound_median": round(float(np.median(bounds)), 4),
        "series": W.shape[2], "windows": len(ends), "days": WINDOW,
        "rho_median": round(float(np.median([r for r, _ in got])), 4),
        "noise_median": round(float(np.median([np.median(n) for _, n in got])), 4),
        "above_noise_q95": int(sum(r > np.percentile(n, 95) for r, n in got))}
    (RESULTS / "predictability.json").write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
