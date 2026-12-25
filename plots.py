"""Draw the figures and the paper's tables from the saved results. Run: python plots.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figstyle import (BAND_BLUE, BAND_GREEN, BAND_ORANGE, BLUE, BLUES, DASH, DOT, FAINT, FULL, GREENS, GREY, INK, LIGHT, MUTED,
                      ORANGE, RUSTS, clean, dot, label, panel, plt, save)
from theory import correlation_limits, horizon_limits, roots

ROOT = Path(__file__).resolve().parent
RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figs", ROOT / "paper" / "tables"
SEED = 20261222                                       # the seed used throughout the paper
EVENTS = {"Lehman": "2008-09-15", "volatility spike": "2018-02-05", "Covid": "2020-02-20", "rate rises": "2022-06-13"}


def ellipse(m):
    """The set x' m^-1 x = 1 of a positive definite 2 x 2 matrix m."""
    t = np.linspace(0, 2 * np.pi, 200)
    return roots(m)[0] @ np.array([np.cos(t), np.sin(t)])


def principle():
    """Theorems 1 and 2: what the same-day covariance and the predictability leave open. All curves are exact."""
    gamma, rho, kappa = np.array([[1, .3], [.3, 1]]), 1 / 3, 2.0
    h_, _ = roots(gamma)
    W, H = FULL, 2.5
    fig = plt.figure(figsize=(W, H))
    box = lambda l, b, w, h: fig.add_axes([l / W, b / H, w / W, h / H])

    # (a) long-run matrices of random autoregressions with predictability 1/3 lie between gamma/2 and 2 gamma
    a = box(.36, .38, 1.88, 1.88)
    rng = np.random.default_rng(SEED)
    for _ in range(40):
        k = rng.standard_normal((2, 2))
        k *= rho / np.linalg.norm(k, 2)
        inv = np.linalg.inv(np.eye(2) - k)
        a.plot(*ellipse(h_ @ inv @ (np.eye(2) - k @ k.T) @ inv.T @ h_), color=BLUES[0], lw=.45)
    u = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for p in ((kappa, 1 / kappa), (1 / kappa, kappa)):               # highest and lowest long-run correlation
        a.plot(*ellipse(h_ @ (u * p) @ u.T @ h_), color=BLUES[3], lw=1.0)
    for m in (gamma / kappa, gamma * kappa):
        a.plot(*ellipse(m), color=ORANGE, lw=1.3)
    a.plot(*ellipse(gamma), color=INK, lw=1.3)
    a.set_xlim(-1.62, 1.62)
    a.set_ylim(-1.62, 1.62)
    a.set_aspect("equal")
    a.set_xticks([-1, 0, 1], ["\u22121", "0", "1"])
    a.set_yticks([-1, 0, 1], ["\u22121", "0", "1"])
    a.set_xlabel("series 1", labelpad=1)
    a.set_ylabel("series 2", labelpad=-2)
    label(a, -1.57, 1.34, r"$2\Gamma$", RUSTS[3])
    a.annotate("", (-.84, .84), (-1.3, 1.31), arrowprops=dict(arrowstyle="-", color=RUSTS[3], lw=.6))
    label(a, .72, -1.5, r"$\Gamma/2$", RUSTS[3])
    a.annotate("", (.42, -.42), (.74, -1.34), arrowprops=dict(arrowstyle="-", color=RUSTS[3], lw=.6))
    label(a, 1.13, -.2, r"$\Gamma$", INK)
    clean(a)
    panel(a, "a", "Long-run covariance matrices", dx=-.14)

    # (b) long-run correlation against same-day correlation
    b = box(2.73, .38, 1.88, 1.88)
    r = np.linspace(-.9999, .9999, 801)
    for q, shade, edge in ((.6, BAND_ORANGE, RUSTS[1]), (1 / 3, RUSTS[0], RUSTS[2]), (.1, RUSTS[1], RUSTS[3])):
        low, high = correlation_limits(r, q)
        b.fill_between(r, low, high, color=shade, lw=0)
        b.plot(r, low, color=edge, lw=.8)
        b.plot(r, high, color=edge, lw=.8)
    b.plot(r, r, color=INK, lw=1.0)
    for v in correlation_limits(.3, rho):
        dot(b, .3, v, BLUES[3], size=4.6)
    b.plot([.3, .3], [-1, 1], color=INK, lw=.5, ls=DOT)
    b.set_xlim(-1, 1)
    b.set_ylim(-1, 1)
    b.set_aspect("equal")
    b.set_xticks([-1, -.5, 0, .5, 1], ["\u22121", "", "0", "", "1"])
    b.set_yticks([-1, -.5, 0, .5, 1], ["\u22121", "", "0", "", "1"])
    b.set_xlabel("same-day correlation", labelpad=1)
    b.set_ylabel("long-run correlation", labelpad=-2)
    for q, x, text in ((.6, -.52, r"$\rho=0.6$"), (1 / 3, -.15, r"$1/3$"), (.1, .17, r"$0.1$")):
        y = correlation_limits(x, q)[1]
        label(b, x - .03, y + .02, text, INK, ha="right", va="bottom", fontsize=6.8)
    clean(b)
    panel(b, "b", "Long-run correlations", dx=-.14)

    # (c) variance of h-day returns per day, as a multiple of the daily variance
    c = box(5.12, .38, 1.76, 1.88)
    days = np.unique(np.r_[np.arange(1, 31), np.round(np.geomspace(30, 250, 30)).astype(int)])
    for q, colour, name, at in ((.6, RUSTS[1], r"$\rho=0.6$", 4.45), (1 / 3, RUSTS[2], r"$1/3$", 2.25), (.1, RUSTS[3], r"$0.1$", 1.38)):
        lim = np.array([horizon_limits(q, int(d), 1001) for d in days])
        c.plot(days, lim[:, 0], color=colour, lw=1.2)
        c.plot(days, lim[:, 1], color=colour, lw=1.2)
        k = (1 + q) / (1 - q)
        for level in (k, 1 / k):
            c.plot([60, 250], [level, level], color=colour, lw=.8, ls=DOT)
        label(c, 110, at, name, INK, ha="center", va="center", fontsize=6.8)
    c.axhline(1, color=INK, lw=1.0)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(1, 250)
    c.set_ylim(.2, 5)
    c.set_xticks([1, 5, 20, 60, 250], ["1", "5", "20", "60", "250"])
    c.set_yticks([.25, .5, 1, 2, 4], ["1/4", "1/2", "1", "2", "4"])
    c.minorticks_off()
    c.set_xlabel("horizon $h$ (days)", labelpad=1)
    c.set_ylabel("variance per day, times daily", labelpad=0)
    clean(c)
    panel(c, "c", "Variance at every horizon", dx=-.16)
    save(fig, "principle", FIG, ROOT / "figures/principle.png")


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
    label(a, 330, .102, "long run,  $3c/(N+3c)$", ORANGE)
    label(a, 140, .012, "same day,  $c/(N+c)$", BLUE)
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
    save(fig, "summary", FIG)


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
    save(fig, "timeline", FIG)


def table(name, spec, head, rows):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (TAB / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n",
                                     encoding="utf-8", newline="\n")


def tables(reg, test, pairs, sim, planted, pred):
    f = pred["full_sample"]
    rows = [[n[0].upper() + n[1:], str(f[n]["series"]), f"{f[n]['rho']:.2f}", f"{f[n]['noise_median']:.2f}", f"{f[n]['noise_q95']:.2f}"]
            for n in ("equities", "credit", "rates", "volatility", "all series", "12 components")]
    w = pred["one_year_windows"]
    rows.append([f"12 comp., one year (median)", str(w["series"]), f"{w['rho_median']:.2f}", f"{w['noise_median']:.2f}", "--"])
    table("predictability", "@{}lcccc@{}", "& & & \\multicolumn{2}{c}{Random signs} \\\\\n\\cmidrule(l){4-5}\nSeries & $N$ & $\\hat\\rho$ & median & 95th", rows)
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
    principle()
    summary(pd.read_csv(RES / "windows.csv"), reg, pd.read_csv(RES / "shuffled_draws.csv"), test, sim, planted)
    timeline(pd.read_csv(RES / "registered_series.csv", index_col=0, parse_dates=True), high)
    tables(reg, test, pd.read_csv(RES / "pairs.csv"), sim, planted, load("predictability.json"))


if __name__ == "__main__":
    main()
