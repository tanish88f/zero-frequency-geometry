"""Load the daily panel written by data/fetch_prices.py, cleaned as in the registered plan."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRICES, RESULTS = ROOT / "data" / "prices", ROOT / "results"
CALIBRATION = ("2013-01-01", "2014-12-31")
CALM = [("2015-06-01", "2017-06-30"), ("2019-04-01", "2019-12-31"), ("2023-06-01", "2024-06-30")]


def load():
    if not (PRICES / "panel.csv").exists():
        raise SystemExit("No data. Run: python data/fetch_prices.py --out data/prices  (see data/README.md)")
    layer = json.loads((PRICES / "columns.json").read_text())
    P = pd.read_csv(PRICES / "panel.csv", index_col=0, parse_dates=True).sort_index()
    P = P[[c for c in P if c in layer]]
    P = P.reindex(pd.bdate_range(P.index[0], P.index[-1])).ffill(limit=1).dropna()
    controls = pd.read_csv(PRICES / "controls.csv", index_col=0, parse_dates=True).sort_index()
    controls = controls.reindex(P.index).ffill(limit=1)
    columns = [np.array([i for i, c in enumerate(P) if layer[c] == L]) for L in "ECRV"]
    return P, controls[["VIX_LEVEL", "MOVE_LEVEL", "CREDIT_LEVEL"]], columns
