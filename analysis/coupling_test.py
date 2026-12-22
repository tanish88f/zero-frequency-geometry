"""Is there more cross-layer covariance in the long run than on the same day? The sign-flip test on real data."""
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd

from market_data import RESULTS, load
sys.path.insert(0, str(RESULTS.parent))
from longrun import LAYERS, WINDOW, excess, factors, off_mask, sign_flip_test, windows

DRAWS, SEED = 9999, 20261222
SIZES, NAMES = list(LAYERS.values()), ["equities", "credit", "rates", "volatility"]


def holm(p):
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


def overlapping(F, ends, mask, T, draws, seed):
    """The same test with overlapping windows: each day gets one sign, shared by every window that contains it."""
    rng, obs = np.random.default_rng(seed), excess(F, mask).mean()
    days = ends[:, None] - WINDOW + np.arange(WINDOW)
    null = np.array([excess(F * rng.choice([-1.0, 1.0], size=T)[days][:, :, None], mask).mean() for _ in range(draws)])
    return obs, null.mean(), (1 + (null >= obs).sum()) / (draws + 1)


def main():
    P, _, columns = load()
    X, dates = P.to_numpy(), P.index
    ends = np.arange(len(X), WINDOW - 1, -WINDOW)[::-1]

    def run(ends, use, draws, ridge=0.01):
        sizes = [SIZES[i] for i in use]
        F = factors(windows(X, ends), [columns[i] for i in use], sizes, centre=False)
        return sign_flip_test(F, off_mask(sizes), draws, SEED, ridge)

    obs, null, p = run(ends, range(4), DRAWS)
    pw = (1 + (null >= obs).sum(0)) / (DRAWS + 1)
    pd.DataFrame({"start": dates[ends - WINDOW].date, "end": dates[ends - 1].date, "excess": obs.round(4),
                  "noise_mean": null.mean(0).round(4), "noise_low": np.percentile(null, 2.5, 0).round(4),
                  "noise_high": np.percentile(null, 97.5, 0).round(4), "p": pw.round(4)}
                 ).to_csv(RESULTS / "windows.csv", index=False, lineterminator="\n")
    main_ = {"windows": len(ends), "excess": obs.mean(), "noise": null.mean(),
             "noise_low": np.percentile(null.mean(1), 2.5), "noise_high": np.percentile(null.mean(1), 97.5), "p": p,
             "windows_below_0.05": int((pw < 0.05).sum())}

    pairs = []
    for a, b in combinations(range(4), 2):
        o, n, q = run(ends, (a, b), DRAWS)
        pairs.append({"pair": f"{NAMES[a]}-{NAMES[b]}", "excess": o.mean(), "noise": n.mean(), "p": q})
    for r, h in zip(pairs, holm([r["p"] for r in pairs])):
        r["p_holm"] = h
    pd.DataFrame(pairs).round(4).to_csv(RESULTS / "pairs.csv", index=False, lineterminator="\n")

    checks = {}
    e63 = np.arange(len(X), WINDOW - 1, -63)[::-1]
    F = factors(windows(X, e63), columns, SIZES, centre=False)
    checks["overlapping windows, one every 63 days"] = overlapping(F, e63, off_mask(SIZES), len(X), 1999, SEED)
    crisis = [any(dates[e - WINDOW] <= pd.Timestamp(d) <= dates[e - 1] for d in ("2008-09-15", "2020-03-16")) for e in ends]
    o, n, q = run(ends[~np.array(crisis)], range(4), 1999)
    checks["without the 2008 and 2020 windows"] = (o.mean(), n.mean(), q)
    for ridge in (0.03, 0.1, 0.3):
        o, n, q = run(ends, range(4), 1999, ridge)
        checks[f"ridge {ridge}"] = (o.mean(), n.mean(), q)
    checks = {k: dict(zip(("excess", "noise", "p"), map(float, v))) for k, v in checks.items()}

    # who follows whom: previous-day correlation between the first component of each layer, whole sample
    F1 = factors(X[None], columns, [1] * 4, centre=False)[0]
    pos = [F1[:, i] * np.sign(np.corrcoef(F1[:, i], X[:, columns[i]].mean(1))[0, 1]) for i in range(4)]
    rng = np.random.default_rng(SEED)
    signs = rng.choice([-1.0, 1.0], size=(1999, len(X)))
    lead = []
    for a in range(4):
        for b in range(4):
            if a != b:
                x = pos[a][:-1] * pos[b][1:]
                o, n = x.mean(), (signs[:, :-1] * signs[:, 1:]) @ x / len(x)
                lead.append({"yesterday": NAMES[a], "today": NAMES[b], "correlation": o, "p": (1 + (np.abs(n) >= abs(o)).sum()) / 2000})
    for r, h in zip(lead, holm([r["p"] for r in lead])):
        r["p_holm"] = h
    pd.DataFrame(lead).round(4).to_csv(RESULTS / "lead_lag.csv", index=False, lineterminator="\n")

    out = {"draws": DRAWS, "seed": SEED, "first_day": str(dates[ends[0] - WINDOW].date()), "last_day": str(dates[-1].date()),
           "main": main_, "checks": checks}
    rnd = lambda v: {k: rnd(x) for k, x in v.items()} if isinstance(v, dict) else round(float(v), 4) if isinstance(v, (float, np.floating)) else v
    (RESULTS / "coupling_test.json").write_text(json.dumps(rnd(out), indent=2) + "\n", newline="\n")
    print(json.dumps(rnd(out), indent=2)); print(pd.DataFrame(pairs).round(4)); print(pd.DataFrame(lead).round(4))


if __name__ == "__main__":
    main()
