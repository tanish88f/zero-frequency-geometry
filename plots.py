"""Draw the figures and the paper's tables from the saved results. Run: python plots.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figstyle import (BAND_BLUE, BAND_GREEN, BAND_ORANGE, BLUE, BLUES, DASH, DOT, FAINT, FULL, GREENS, GREY, INK, LIGHT, MUTED,
                      ORANGE, RUSTS, clean, dot, label, panel, plt, save)
from longrun import matched_var

ROOT = Path(__file__).resolve().parent
RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figs", ROOT / "paper" / "tables"
SEED = 20261222                                       # the seed used throughout the paper
EVENTS = {"Lehman": "2008-09-15", "volatility spike": "2018-02-05", "Covid": "2020-02-20", "rate rises": "2022-06-13"}


def horizon_covariance(gamma, a, days):
    """Covariance of h-day sums divided by h, for h = 1..days, of the VAR(1) with matrix `a` and same-day `gamma`."""
    lag, total, tilt, out = gamma.copy(), gamma.copy(), np.zeros((2, 2)), []
    for h in range(1, days + 1):
        out.append((h * total - tilt) / h)               # sum over |l| < h of (1 - |l|/h) Gamma(l)
        lag = a @ lag
        total, tilt = total + lag + lag.T, tilt + h * (lag + lag.T)
    return np.array(out)


def ellipse(cov):
    """The 95% contour of a centred bivariate normal law with covariance `cov`."""
    t = np.linspace(0, 2 * np.pi, 200)
    w, v = np.linalg.eigh(cov)
    return np.sqrt(5.991) * (v * np.sqrt(w)) @ np.array([np.cos(t), np.sin(t)])


def idea():
    """Theorem 1 for two markets: one same-day covariance, three long runs. Exact curves and simulated returns."""
    days, gamma = 500, np.array([[1, .3], [.3, 1]])
    z = np.random.default_rng(SEED).standard_normal((days + 200, 2))
    models = []
    for r in (.9, .3, -.6):
        a, omega = matched_var(gamma, 4 * np.array([[1, r], [r, 1]]))
        w, v = np.linalg.eigh(omega)
        e = z @ ((v * np.sqrt(w)) @ v.T)
        x = np.zeros_like(e)
        for t in range(1, len(e)):
            x[t] = a @ x[t - 1] + e[t]
        models.append((r, a, x[-days:]))

    W, H = FULL, 4.42
    fig = plt.figure(figsize=(W, H))
    box = lambda l, b, w, h: fig.add_axes([l / W, b / H, w / W, h / H])
    side, gap, left = 1.19, .09, .36
    xs = [left + k * (side + gap) for k in range(3)]
    horizons = (1, 5, 20)
    for k, ((r, a, x), x0) in enumerate(zip(models, xs)):
        color = (BLUE, MUTED, ORANGE)[k]
        ramp = (BLUES, ("#c9cbce", "#a3a7ac", "#777b80", "#4a4d51", "#222426"), RUSTS)[k]
        top, mid, low = box(x0, 2.91, side, side), box(x0, 1.33, side, side), box(x0, .3, side, .53)

        top.plot(*x.T, ".", ms=2.1, color=GREY, mew=0)
        top.plot(*ellipse(gamma), color=INK, lw=.9)
        fig.text((x0 + side / 2) / W, (H - .02) / H, "long-run correlation " + f"{r:.1f}".replace("-", "−"),
                 ha="center", va="top", color=color, fontsize=8)

        cov = horizon_covariance(gamma, a, 20)
        s = 4 * np.array([[1, r], [r, 1]])
        mid.fill(*ellipse(s), color=ramp[0], alpha=.22, lw=0)
        mid.plot(*ellipse(s), color=ramp[3], lw=1.3)
        for h, c in zip(horizons, (ramp[0], ramp[1], ramp[2])):
            mid.plot(*ellipse(cov[h - 1]), color=c if h > 1 else INK, lw=.9)

        walk = x.cumsum(0)
        low.plot(walk[:, 0], color=ramp[3], lw=.9)
        low.plot(walk[:, 1], color=ramp[1], lw=.9)
        low.axhline(0, color=FAINT, lw=.5, zorder=0)

        for ax, lim in ((top, 3.9), (mid, 6.3)):
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ticks = (-3, 0, 3) if ax is top else (-4, 0, 4)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks, [str(t).replace("-", "−") for t in ticks] if k == 0 else [])
            clean(ax)
        low.set_xlim(0, days)
        low.set_ylim(-78, 92)
        low.set_xticks([0, 250, 500], ["0", "250", "500" if k == 2 else ""])
        low.set_yticks([-50, 0, 50], ["−50", "0", "50"] if k == 0 else [])
        clean(low)
        if k == 0:
            top.set_ylabel("market 2", labelpad=0)
            mid.set_ylabel("market 2", labelpad=0)
            low.set_ylabel("running sum", labelpad=-1)
        if k == 1:
            mid.set_xlabel("market 1", labelpad=1)
            low.set_xlabel("day", labelpad=0)

    head = lambda y, t: fig.text(.004, y / H, t, ha="left", va="bottom", fontsize=8)
    head(4.14, "(a)  one day: the same law")
    head(2.57, "(b)  per-day covariance of $h$-day sums:  black $h=1$; lines darken for $h=5$, $20$, $\\infty$")
    head(.87, "(c)  running sums of market 1 (dark) and market 2 (light)")

    d = box(4.73, 1.33, 2.19, 2.77)
    h = np.arange(1, 401)
    for r, a, _ in models:
        cov = horizon_covariance(gamma, a, 400)
        color = BLUE if r > .5 else (MUTED if r > 0 else ORANGE)
        rho = cov[:, 0, 1] / np.sqrt(cov[:, 0, 0] * cov[:, 1, 1])
        d.plot(h, rho, color=color, lw=1.4)
        d.axhline(r, color=color, lw=.7, ls=DASH)
        for m in horizons:
            dot(d, m, rho[m - 1], color, size=3.6)
    dot(d, 1, .3, INK, size=5)
    d.fill_between(h, .3, correlation_of(gamma, models[0][1], h), color=BAND_BLUE, lw=0, zorder=0)
    d.fill_between(h, correlation_of(gamma, models[2][1], h), .3, color=BAND_ORANGE, lw=0, zorder=0)
    d.set_xscale("log")
    d.set_xlim(.85, 400)
    d.set_xticks([1, 5, 20, 100, 400], ["1", "5", "20", "100", "400"])
    d.minorticks_off()
    d.set_ylim(-.75, 1.02)
    d.set_yticks([-.6, 0, .3, .9], ["−0.6", "0", "0.3", "0.9"])
    d.set_xlabel("return interval (days)")
    d.set_ylabel("correlation of the two markets", labelpad=0)
    label(d, 30, .965, "hidden link, up", BLUE)
    label(d, 30, .335, "none", MUTED)
    label(d, 30, -.71, "hidden link, down", ORANGE)
    label(d, 1.15, .22, "same day: 0.3", INK, va="top")
    clean(d)
    fig.text(4.36 / W, 4.14 / H, "(d)  correlation by interval", fontsize=8, va="bottom")
    save(fig, "idea", FIG, ROOT / "figures/idea.png")


def correlation_of(gamma, a, h):
    cov = horizon_covariance(gamma, a, int(h[-1]))
    return cov[:, 0, 1] / np.sqrt(cov[:, 0, 0] * cov[:, 1, 1])


def summary(win, reg, shuffled, test, sim, planted):
    W, H = FULL, 4.45
    fig = plt.figure(figsize=(W, H))
    box = lambda l, b, w, h: fig.add_axes([l / W, b / H, w / W, h / H])

    # (a) the noise floor, from the first-order formulas of the paper
    a = box(.47, 2.67, 2.45, 1.52)
    n, m = 12, 106
    T = np.geomspace(126, 2520, 200)
    same, long_ = m / T / (n + m / T), 3 * m / T / (n + 3 * m / T)
    a.fill_between(T, same, long_, color=BAND_ORANGE, lw=0)
    a.plot(T, long_, color=ORANGE)
    a.plot(T, same, color=BLUE)
    floor = sim["noise_floor"]
    dot(a, 252, floor["long_run"], ORANGE)
    dot(a, 252, floor["same_day"], BLUE)
    a.plot([252, 252], [0, floor["long_run"]], color=INK, lw=.6, ls=DOT)
    a.set_xscale("log")
    a.set_xticks([126, 252, 504, 1260, 2520], ["126", "252", "504", "1260", "2520"])
    a.minorticks_off()
    a.set_xlim(126, 2520)
    a.set_ylim(0, .19)
    a.set_yticks([0, .05, .1, .15])
    a.set_xlabel("window length $W$ (days)")
    a.set_ylabel("cross-layer share, no link", labelpad=1)
    label(a, 330, .102, "long run,  $3q/(N+3q)$", ORANGE)
    label(a, 140, .012, "same day,  $q/(N+q)$", BLUE)
    label(a, 262, .056, "gap with\nnothing there", RUSTS[3], va="center", fontsize=6.6)
    clean(a)
    panel(a, "a", "Noise alone separates the two shares", dx=-.17)

    # (b) both planned rules on shuffled data
    b = box(3.83, 2.67, 2.62, 1.52)
    mb = box(6.49, 2.67, .46, 1.52)
    x, y = shuffled.r2.to_numpy(), shuffled.false_alarm_mean.to_numpy() * 100
    b.axvspan(.15, .9, 0, 8 / 106, color=BAND_GREEN, lw=0)
    b.plot(x, y, ".", ms=2.6, color=GREY, mew=0, alpha=.75)
    b.axvline(.9, color=INK, lw=.8, ls=DASH)
    b.axhline(5, color=INK, lw=.8, ls=DASH)
    real = reg["real_same_step"]
    dot(b, real["r2"], 100 * real["false_alarm_mean"], ORANGE, size=6.5, marker="D", zorder=5)
    label(b, real["r2"] - .025, 100 * real["false_alarm_mean"], "real markets", RUSTS[3], ha="right", va="center", zorder=6)
    label(b, .17, 1.2, "passes both rules", GREENS[4], fontsize=6.6, va="center")
    label(b, .893, 99, "rule 1: $R^2<0.9$", ha="right", va="top", fontsize=6.6)
    label(b, .17, 7, "rule 2: under 5%", fontsize=6.6, va="bottom")
    b.set_xlim(.15, 1.0)
    b.set_ylim(-3, 103)
    b.set_xticks([.2, .4, .6, .8])
    b.set_xlabel("$R^2$ on same-day statistics")
    b.set_ylabel("calm false alarms (%)", labelpad=1)
    clean(b)
    mb.hist(y, bins=np.arange(0, 101, 5), weights=np.full(len(y), 100 / len(y)), orientation="horizontal",
            color=LIGHT, edgecolor=GREY, lw=.4)
    mb.set_ylim(-3, 103)
    mb.set_yticks([])
    mb.set_xticks([0, 30], ["0", "30%"])
    clean(mb)
    mb.spines["left"].set_visible(False)
    panel(b, "b", "The planned rules on 1,000 shuffled copies", dx=-.14)

    # (c) the sign-flip test, window by window and on average
    c = box(.47, .4, 4.0, 1.62)
    xs = np.arange(len(win))
    c.bar(xs, win.noise_high - win.noise_low, bottom=win.noise_low, width=.62, color=LIGHT, label="95% of flipped copies")
    c.hlines(win.noise_mean, xs - .31, xs + .31, color=GREY, lw=1.1, label="their mean")
    dot(c, xs, win.excess, BLUE, label="measured")
    mn = test["main"]
    k = len(win) + .9
    c.bar(k, mn["noise_high"] - mn["noise_low"], bottom=mn["noise_low"], width=.8, color=LIGHT)
    c.hlines(mn["noise"], k - .4, k + .4, color=GREY, lw=1.1)
    dot(c, k, mn["excess"], BLUE, size=6)
    c.axvline(len(win) - .05, color=FAINT, lw=.6)
    c.axhline(0, color=INK, lw=.7)
    label(c, k + .1, .066, f"$p={mn['p']:.2f}$", ha="center")
    c.set_xticks(list(xs[::2]) + [k], [str(e)[:4] for e in win.end[::2]] + ["mean"])
    c.set_xlim(-.6, k + .75)
    c.set_ylim(-.09, .285)
    c.set_yticks([0, .1, .2])
    c.set_xlabel("end of each separate one-year window")
    c.set_ylabel("long-run minus same-day share", labelpad=1)
    c.legend(loc="upper left", ncol=3, handletextpad=.4, columnspacing=1.1, borderaxespad=0, fontsize=6.6)
    clean(c)
    panel(c, "c", "The sign-flip test finds no reliable excess", dx=-.1)

    # (d) what the test would have seen
    d = box(4.98, .4, 1.9, 1.62)
    pl = planted["test"]
    s = [r for r in sim["test"] if r["volatility"].startswith("clustered")]
    for rows, color, mk, name in ((s, GREY, "s", "simulated"), (pl, BLUE, "o", "planted in\nreal returns")):
        tx, ty = [abs(r["true_excess"]) for r in rows], [100 * r["reject_5pct"] for r in rows]
        d.plot(tx, ty, color=color, lw=1.1)
        dot(d, tx, ty, color, marker=mk, size=4)
    gap = mn["excess"] - mn["noise"]
    d.axvline(gap, color=ORANGE, lw=1.1)
    d.axhline(5, color=INK, lw=.7, ls=DASH)
    label(d, gap + .004, 17, f"measured minus noise, {gap:.3f}", RUSTS[3], va="center", fontsize=6.6)
    label(d, .058, 66, "simulated", MUTED, fontsize=6.6)
    label(d, .046, 49, "planted in real returns", BLUES[3], fontsize=6.6, va="center")
    label(d, .149, 7, "nominal 5%", ha="right", fontsize=6.6)
    d.set_xlim(-.003, .15)
    d.set_ylim(0, 106)
    d.set_xticks([0, .05, .1, .15], ["0", "0.05", "0.10", "0.15"])
    d.set_yticks([0, 50, 100])
    d.set_xlabel("true difference")
    d.set_ylabel("rejected at 5% (%)", labelpad=0)
    clean(d)
    panel(d, "d", "What it can see", dx=-.2)
    save(fig, "summary", FIG, ROOT / "figures/summary.png")


def timeline(s, high):
    W, H = FULL, 3.05
    fig = plt.figure(figsize=(W, H))
    box = lambda l, b, w, h: fig.add_axes([l / W, b / H, w / W, h / H])
    top, ax = box(.45, 1.65, 6.5, 1.18), box(.45, .22, 6.5, 1.18)
    for q in (top, ax):
        q.axvspan(pd.Timestamp("2013-01-01"), pd.Timestamp("2014-12-31"), color="#eeeff1", lw=0)
        q.set_xlim(s.index[0], s.index[-1])
        for d in EVENTS.values():
            q.axvline(pd.Timestamp(d), color=INK, lw=.7, ls=DOT)
        clean(q)
    top.fill_between(s.index, s.offmass_G, s.offmass_S, where=s.offmass_S >= s.offmass_G, color=BLUES[0], lw=0, interpolate=False)
    top.fill_between(s.index, s.offmass_S, s.offmass_G, where=s.offmass_S < s.offmass_G, color=RUSTS[0], lw=0, interpolate=False)
    top.plot(s.index, s.offmass_S, color=BLUES[3], lw=.7)
    top.plot(s.index, s.offmass_G, color=INK, lw=.7)
    top.set_ylim(.22, .76)
    top.set_yticks([.3, .5, .7])
    top.set_ylabel("cross-layer share", labelpad=1)
    for name, d in EVENTS.items():
        left = name == "volatility spike"
        label(top, pd.Timestamp(d) + pd.Timedelta(days=-45 if left else 45), .755, name, ha="right" if left else "left",
              va="top", fontsize=6.8)
    label(top, pd.Timestamp("2015-03-01"), .63, "long run", BLUES[4])
    label(top, pd.Timestamp("2016-05-01"), .63, "same day", INK)
    ax.plot(s.index, s.HS, color=BLUES[3], lw=.7)
    ax.fill_between(s.index, high, s.HS, where=s.HS > high, color=ORANGE, lw=0, interpolate=False)
    ax.axhline(high, color=INK, lw=.8, ls=DASH)
    ax.set_ylim(s.HS.min() - .4, s.HS.max() + .6)
    ax.set_yticks([-4, 0, 4], ["−4", "0", "4"])
    ax.set_ylabel("score", labelpad=1)
    label(ax, pd.Timestamp("2022-09-01"), high + .2, "alarm level", va="bottom", fontsize=6.8)
    label(ax, pd.Timestamp("2014-01-01"), s.HS.min(), "calibration", MUTED, ha="center", fontsize=6.8)
    fig.text(.004, 2.88 / H, "(a)", fontsize=8)
    fig.text(.004, 1.45 / H, "(b)", fontsize=8)
    save(fig, "timeline", FIG, ROOT / "figures/timeline.png")


def table(name, spec, head, rows):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (TAB / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n",
                                     encoding="utf-8", newline="\n")


def tables(reg, test, pairs, sim, planted):
    p, real = reg["shuffled_percentiles_5_50_95"], reg["real_daily_windows"]
    pc = lambda v: f"{100 * v:.0f}\\%"
    rows = [["$R^2$ on same-day statistics", f"{real['r2']:.2f}", f"{p['r2'][1]:.2f}", f"{p['r2'][0]:.2f} to {p['r2'][2]:.2f}", "below 0.90"],
            ["Residual standard deviation", f"{real['residual_sd']:.3f}", f"{p['residual_sd'][1]:.3f}",
             f"{p['residual_sd'][0]:.3f} to {p['residual_sd'][2]:.3f}", "above zero"],
            ["Calm false alarms", pc(real["false_alarm_mean"]), pc(p["false_alarm_mean"][1]),
             f"{pc(p['false_alarm_mean'][0])} to {pc(p['false_alarm_mean'][2])}", "below 5\\%"]]
    table("registered", "@{}lcccc@{}", "& Real & Shuffled, median & Shuffled, 5th to 95th percentile & Pass mark", rows)
    m = test["main"]
    f = lambda label, r: [label, f"{r['excess']:.3f}", f"{r['noise']:.3f}", f"{r['p']:.2f}"]
    rows = [f("18 separate windows (main test)", m)] + [f(k[0].upper() + k[1:].replace(", one every", ", every"), v) for k, v in test["checks"].items()]
    table("test", "@{}lccc@{}", "& Measured & Mean from noise & $p$", rows)
    rows = [[r.pair.capitalize().replace("-", "--"), f"${r.excess:.3f}$", f"{r.noise:.3f}", f"{r.p:.3f}", f"{r.p_holm:.2f}"] for r in pairs.itertuples()]
    table("pairs", "@{}lcccc@{}", "Pair & Measured & Mean from noise & $p$ & $p$, adjusted", rows)
    kind = {"constant, Gaussian": "Simulated, constant volatility", "clustered, asymmetric, fat-tailed": "Simulated, clustered volatility"}
    rows = [[kind[r["volatility"]], f"{abs(r['true_excess']):.3f}", pc(r["reject_5pct"]), str(r["replications"])]
            for r in sim["test"] if r["a"] <= 0.1]
    rows += [["Real returns, link planted", f"{r['true_excess']:.3f}", pc(r["reject_5pct"]), str(r["replications"])] for r in planted["test"]]
    table("simulation", "@{}lccc@{}", "Data & True difference & Rejected at 5\\% & Samples", rows)


def main():
    TAB.mkdir(exist_ok=True)
    load = lambda n: json.loads((RES / n).read_text())
    reg, test, sim = load("registered_checks.json"), load("coupling_test.json"), load("simulation.json")
    high = json.loads((ROOT / "registration" / "registered_results.json").read_text())["thresholds"]["HS_high_95"]
    planted = load("planted_link.json")
    idea()
    summary(pd.read_csv(RES / "windows.csv"), reg, pd.read_csv(RES / "shuffled_draws.csv"), test, sim, planted)
    timeline(pd.read_csv(RES / "registered_series.csv", index_col=0, parse_dates=True), high)
    tables(reg, test, pd.read_csv(RES / "pairs.csv"), sim, planted)


if __name__ == "__main__":
    main()
