"""Draw the figures and the paper's tables from the saved results. Run: python plots.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES, FIG, TAB = ROOT / "results", ROOT / "figures", ROOT / "paper" / "tables"
INK, MUTED, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#b9b9b9"
EVENTS = {"Lehman": "2008-09-15", "Volatility spike": "2018-02-05", "Covid": "2020-02-20", "Rate rises": "2022-06-13"}


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=MUTED, labelsize=9.5)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(ROOT / "paper" / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def summary(win, reg, shuffled):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1, 1.25]})
    fa = shuffled.false_alarm_mean * 100
    a.hist(fa, bins=np.arange(0, 101, 5), weights=np.full(len(fa), 100 / len(fa)), color=GREY, rwidth=0.9)
    real = reg["real_daily_windows"]["false_alarm_mean"] * 100
    a.axvline(5, color=INK, lw=1.2, ls=(0, (4, 3)))
    a.axvline(real, ymax=0.84, color=ORANGE, lw=2)
    top = a.get_ylim()[1]
    a.text(real + 2, top * 0.84, f"real markets, {real:.0f}%", fontsize=9.5, color=INK)
    a.text(6.5, top * 0.99, "limit, 5%", fontsize=9.5, color=INK, va="bottom")
    a.set_ylim(0, top * 1.1)
    a.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    a.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    a.set_xlabel("false alarms in calm periods", fontsize=9.5, color=MUTED)
    a.set_title("First test, on shuffled days (share of draws)", loc="left", fontsize=11, pad=10)
    style(a)

    x = np.arange(len(win))
    b.bar(x, win.noise_high - win.noise_low, bottom=win.noise_low, width=0.62, color="#dedede", label="range from noise alone (95%)")
    b.plot(x, win.excess, "o", color=BLUE, ms=8, mec="white", mew=1.3, label="measured")
    b.axhline(0, color=MUTED, lw=0.9)
    b.set_xticks(x[::3], [str(e)[:4] for e in win.end[::3]])
    b.set_xlabel("year in which each 252-day window ends", fontsize=9.5, color=MUTED)
    b.set_title("Second test: long-run minus same-day coupling", loc="left", fontsize=11, pad=10)
    b.set_ylim(win.noise_low.min() - 0.01, max(win.noise_high.max(), win.excess.max()) * 1.28)
    b.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2, handletextpad=0.5, columnspacing=1.4)
    style(b)
    fig.tight_layout(w_pad=3)
    save(fig, "summary")


def timeline(s, high):
    fig, ax = plt.subplots(figsize=(10.6, 3.6))
    ax.axvspan(pd.Timestamp("2013-01-01"), pd.Timestamp("2014-12-31"), color="#eef4fc", lw=0)
    ax.plot(s.index, s.HS, color=BLUE, lw=1.3)
    ax.axhline(high, color=INK, lw=1, ls=(0, (4, 3)))
    lo, hi = s.HS.min(), s.HS.max()
    ax.set_ylim(lo - 0.4, hi + 1.9)
    for name, d in EVENTS.items():
        ax.axvline(pd.Timestamp(d), color=ORANGE, lw=1.2)
        left = name == "Volatility spike"
        ax.text(pd.Timestamp(d) + pd.Timedelta(days=-45 if left else 45), hi + 1.0, name, fontsize=9.5, ha="right" if left else "left")
    ax.text(pd.Timestamp("2014-01-01"), lo, "calibration", fontsize=9.5, color=MUTED, ha="center")
    ax.text(pd.Timestamp("2022-09-01"), high + 0.2, "alarm level", fontsize=9.5, color=MUTED)
    ax.set_ylabel("hidden synchronization score", fontsize=9.5, color=MUTED)
    style(ax)
    save(fig, "timeline")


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
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK})
    TAB.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    load = lambda n: json.loads((RES / n).read_text())
    reg, test, sim = load("registered_checks.json"), load("coupling_test.json"), load("simulation.json")
    high = json.loads((ROOT / "registration" / "registered_results.json").read_text())["thresholds"]["HS_high_95"]
    summary(pd.read_csv(RES / "windows.csv"), reg, pd.read_csv(RES / "shuffled_draws.csv"))
    timeline(pd.read_csv(RES / "registered_series.csv", index_col=0, parse_dates=True), high)
    tables(reg, test, pd.read_csv(RES / "pairs.csv"), sim, load("planted_link.json"))


if __name__ == "__main__":
    main()
