"""Download the daily panel used in the paper from Yahoo Finance.

    pip install yfinance
    python data/fetch_prices.py --out data/prices

Funds enter as log returns and volatility indices as daily changes, on business days, with gaps of one day filled.
The sample starts at the first date from which every market keeps enough series with at least 95% coverage. Writes
panel.csv, columns.json (series -> market), controls.csv (index levels used by the planned rules) and a short report.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

TICKERS = {"E": "SPY QQQ IWM DIA XLK XLF XLE XLV XLY XLP XLI XLU XLB",            # equities
           "C": "LQD HYG JNK PHB CSJ IGSB IGIB VCIT VCSH SHYG SJNK",              # corporate bonds (late ones drop out)
           "R": "SHY IEF TLT IEI",                                                # Treasuries
           "V": "^VIX ^VVIX ^VIX3M ^VXN ^MOVE"}                                   # volatility indices
LEVEL_CONTROLS = {"^VIX": "VIX_LEVEL", "^MOVE": "MOVE_LEVEL"}
MIN_SERIES = {"E": 6, "C": 2, "R": 3, "V": 2}
COVERAGE, MIN_ROWS = 0.95, 252 + 60


def download(start, end, pause=1.0):
    """Adjusted closes, one ticker at a time."""
    import yfinance as yf
    out = {}
    for ticker in " ".join(TICKERS.values()).split():
        try:
            raw = yf.download(tickers=ticker, start=start, end=end, interval="1d", group_by="ticker", auto_adjust=True,
                              actions=False, keepna=True, progress=False, timeout=30)
            frame = raw[ticker] if isinstance(raw.columns, pd.MultiIndex) else raw
            if frame["Close"].notna().any():
                out[ticker] = frame["Close"]
        except Exception as error:                       # a symbol that fails is reported as missing
            print(ticker, "failed:", error)
        time.sleep(pause)
    if not out:
        raise SystemExit("No data downloaded. Check the network and the yfinance version.")
    return pd.concat(out, axis=1).sort_index()


def build(close, start, end):
    """The panel, the level controls and the market of each series, from a table of closing prices."""
    market, series, controls = {}, {}, {}
    for layer, tickers in TICKERS.items():
        for ticker in tickers.split():
            if ticker not in close:
                continue
            x = pd.to_numeric(close[ticker], errors="coerce")
            name = f"{layer}_{ticker.lstrip('^')}"
            series[name] = x.diff() if layer == "V" else np.log(x.where(x > 0)).diff()
            market[name] = layer
            if ticker in LEVEL_CONTROLS:
                controls[LEVEL_CONTROLS[ticker]] = x
    panel, controls = pd.DataFrame(series).sort_index(), pd.DataFrame(controls).sort_index()
    if "HYG" in close and "LQD" in close:
        hyg, lqd = (pd.to_numeric(close[t], errors="coerce") for t in ("HYG", "LQD"))
        controls["CREDIT_LEVEL"] = np.log(hyg.where(hyg > 0) / lqd.where(lqd > 0))

    days = pd.bdate_range(start, pd.Timestamp(end) - pd.Timedelta(days=1))
    panel, controls = panel.reindex(days).ffill(limit=1), controls.reindex(days).ffill(limit=1)
    for first in sorted({d for c in panel for d in panel.index[panel[c].notna()]}):
        sub = panel.loc[first:]
        if len(sub) < MIN_ROWS:
            raise SystemExit("Too few series with enough coverage for one of the markets.")
        keep = [c for c in panel if sub[c].notna().mean() >= COVERAGE]
        if all(sum(market[c] == L for c in keep) >= n for L, n in MIN_SERIES.items()):
            break
    else:
        raise SystemExit("No series could be kept.")
    panel = panel.loc[first:, keep].dropna()
    controls = controls.loc[first:].reindex(panel.index).ffill(limit=1)
    controls = controls[[c for c in controls if controls[c].notna().mean() >= COVERAGE]]
    if len(panel) < MIN_ROWS:
        raise SystemExit(f"Panel too short after cleaning: {len(panel)} days.")
    return panel, controls, {c: market[c] for c in panel}


def main():
    ap = argparse.ArgumentParser(description="Build the daily panel from Yahoo Finance.")
    ap.add_argument("--out", default="data/prices")
    ap.add_argument("--start", default="2007-01-01")
    ap.add_argument("--end", default="2025-01-01", help="exclusive")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    panel, controls, market = build(download(args.start, args.end), args.start, args.end)
    panel.to_csv(out / "panel.csv", index_label="date")
    controls.to_csv(out / "controls.csv", index_label="date")
    (out / "columns.json").write_text(json.dumps(market, indent=2) + "\n")
    report = {"first_day": str(panel.index[0].date()), "last_day": str(panel.index[-1].date()), "days": len(panel),
              "series": {L: [c for c in market if market[c] == L] for L in MIN_SERIES}}
    (out / "data_quality_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
