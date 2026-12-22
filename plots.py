"""Draw the figures and the paper's tables from the saved results. Run: python plots.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figstyle import BLUE, BLUES, DASH, FULL, GREY, INK, LIGHT, MUTED, ORANGE, clean, dot, panel, plt, save
from longrun import matched_var

ROOT = Path(__file__).resolve().parent
RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figs", ROOT / "paper" / "tables"
EVENTS = {"Lehman": "2008-09-15", "volatility spike": "2018-02-05", "Covid": "2020-02-20", "rate rises": "2022-06-13"}


def correlation_by_horizon(long_run, same_day=0.3, days=400):
    """Correlation of h-day sums of two series with a given same-day and long-run correlation (Theorem 1)."""
    gamma, s = np.array([[1, same_day], [same_day, 1]]), 4 * np.array([[1, long_run], [long_run, 1]])
    a = matched_var(gamma, s)[0]
    lag, total, tilt, out = gamma.copy(), gamma.copy(), np.zeros((2, 2)), []
    for h in range(1, days + 1):
        v = h * total - tilt                              # sum over |l| < h of (h - |l|) Gamma(l)
        out.append(v[0, 1] / np.sqrt(v[0, 0] * v[1, 1]))
        lag = a @ lag
        total, tilt = total + lag + lag.T, tilt + h * (lag + lag.T)
    return np.array(out)


def summary(win, reg, shuffled):
    fig = plt.figure(figsize=(FULL, 2.35))
    a, b, c = (fig.add_axes([left, .2, width, .65]) for left, width in ((.062, .255), (.388, .235), (.70, .29)))
    h = np.arange(1, 401)
    for r, color in ((.9, BLUES[3]), (.3, BLUES[2]), (-.6, BLUES[0])):
        a.plot(h, correlation_by_horizon(r), color=color)
    dot(a, 1, .3, INK)
    for r, y in ((.9, .6), (.3, .335), (-.6, -.36)):
        a.text(330, y, f"long run {r:.1f}".replace("-", "−"), fontsize=7, ha="right", va="center" if r != .3 else "bottom")
    a.set_xscale("log")
    a.set_xticks([1, 10, 100], ["1", "10", "100"])
    a.minorticks_off()
    a.set_ylim(-.65, .98)
    a.set_yticks([-.5, 0, .5])
    a.set_xlabel("return interval (days)")
    a.set_ylabel("correlation of two markets", labelpad=1)
    clean(a)
    panel(a, "a", "One same day, three long runs")

    fa = shuffled.false_alarm_mean * 100
    b.hist(fa, bins=np.arange(0, 101, 5), weights=np.full(len(fa), 100 / len(fa)), color=GREY, rwidth=.86)
    real, top = reg["real_daily_windows"]["false_alarm_mean"] * 100, b.get_ylim()[1]
    b.plot([5, 5], [0, top * 1.02], color=INK, lw=.9, ls=DASH)
    b.plot([real, real], [0, top * .8], color=ORANGE, lw=1.6)
    b.text(6.5, top * .97, "limit 5%", fontsize=7)
    b.text(real + 2, top * .74, f"real markets {real:.0f}%", fontsize=7)
    b.set_ylim(0, top * 1.06)
    b.set_xticks([0, 50, 100])
    b.set_xlabel("false alarms in calm periods (%)")
    b.set_ylabel("shuffled copies (%)", labelpad=1)
    clean(b)
    panel(b, "b", "The planned test on noise")

    x = np.arange(len(win))
    c.bar(x, win.noise_high - win.noise_low, bottom=win.noise_low, width=.66, color=LIGHT, label="no link, 95%")
    c.axhline(0, color=INK, lw=.8)
    dot(c, x, win.excess, BLUE, label="measured")
    c.set_xticks(x[::4], [str(e)[:4] for e in win.end[::4]])
    c.set_yticks([0, .1, .2])
    c.set_xlabel("end of the one-year window")
    c.set_ylabel("long-run minus same-day share", labelpad=1)
    c.set_ylim(win.noise_low.min() - .01, win.noise_high.max() * 1.3)
    c.legend(loc="upper left", bbox_to_anchor=(-.02, 1.05), ncol=2, handletextpad=.4, columnspacing=1.2)
    clean(c)
    panel(c, "c", "The sign-flip test")
    save(fig, "summary", FIG, ROOT / "figures/summary.png")


def timeline(s, high):
    fig = plt.figure(figsize=(FULL, 2.05))
    ax = fig.add_axes([.05, .12, .94, .82])
    ax.axvspan(pd.Timestamp("2013-01-01"), pd.Timestamp("2014-12-31"), color="#eef4fc", lw=0)
    ax.plot(s.index, s.HS, color=BLUE, lw=.9)
    ax.axhline(high, color=INK, lw=.9, ls=DASH)
    lo, hi = s.HS.min(), s.HS.max()
    ax.set_ylim(lo - .4, hi + 1.6)
    for name, d in EVENTS.items():
        d, left = pd.Timestamp(d), name == "volatility spike"
        ax.plot([d, d], [lo - .4, hi + 1.4], color=ORANGE, lw=1)
        ax.text(d + pd.Timedelta(days=-45 if left else 45), hi + 1.4, name, fontsize=7, ha="right" if left else "left", va="top")
    ax.text(pd.Timestamp("2014-01-01"), lo, "calibration", fontsize=7, color=MUTED, ha="center")
    ax.text(pd.Timestamp("2022-09-01"), high + .15, "alarm level", fontsize=7, va="bottom")
    ax.set_ylabel("score", labelpad=1)
    ax.set_xlim(s.index[0], s.index[-1])
    clean(ax)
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
    summary(pd.read_csv(RES / "windows.csv"), reg, pd.read_csv(RES / "shuffled_draws.csv"))
    timeline(pd.read_csv(RES / "registered_series.csv", index_col=0, parse_dates=True), high)
    tables(reg, test, pd.read_csv(RES / "pairs.csv"), sim, load("planted_link.json"))


if __name__ == "__main__":
    main()
