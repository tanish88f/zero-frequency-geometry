"""
LSP Stage 4A — Real-data NON-VACUOUSNESS test harness (FROZEN protocol executor).

PATCHED IMPLEMENTATION NOTES (protocol unchanged):
  1. Outputs are written to --out / current directory, not a hard-coded path.
  2. Within-layer PCs are refit inside each rolling window, as specified in the
     pre-registration. This removes full-sample PCA look-ahead.
  3. Ridge c is selected on the calm window using the lag-1 autocorrelation of the
     ORTHOGONALITY residual, not raw offmass_S.
  4. The calibration orthogonality regression is reused to compute residuals outside
     calibration; it is not refit on the full sample.
  5. Real-data loading now validates the layer map and implements the stated missing
     data policy: at most one business-day forward fill, then drop remaining missing
     rows and exclude >5% missing series.
  6. Optional controls.csv is supported for VIX/MOVE/credit-level controls.

PRIMARY QUESTION:
Does zero-frequency delocalization (off-block mass of S(0)) carry information
orthogonal to contemporaneous covariance / correlation / PCA in real data?

PRIMARY STATISTIC:
    offmass_S = off-block (cross-layer) Frobenius mass of S_hat(0).

This file runs on REAL data when a data directory of layer panels is provided.
With no real data it runs a clearly labelled SYNTHETIC DRY RUN that exercises the
full pipeline end-to-end. The synthetic run is NOT a Stage-4A result.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.linalg import eigvals, eigvalsh, inv


# ----------------------------- frozen config -----------------------------
W_PRIMARY   = 252
RIDGE_GRID  = [0.01, 0.03, 0.1, 0.3, 1.0]
DELTA       = 0.02
CALM_CALIB  = ("2013-01-01", "2014-12-31")
HOLDOUT     = ("2007-01-01", "2024-12-31")
CALM_HOLD   = [
    ("2015-06-01", "2017-06-30"),
    ("2019-04-01", "2019-12-31"),
    ("2023-06-01", "2024-06-30"),
]
CRISES = {
    "GFC_2008":     "2008-09-15",
    "Volmageddon":  "2018-02-05",
    "COVID":        "2020-02-20",
    "Rates_2022":   "2022-06-13",
}
LAYERS = ["E", "C", "R", "V"]
K_PER_LAYER = {"E": 4, "C": 3, "R": 3, "V": 2}
BASE_CTRL_COLS = ["offmass_G", "avg_corr", "PC1_share", "realized_vol"]
OPTIONAL_CONTROL_NAMES = [
    "VIX", "VIX_LEVEL", "MOVE", "MOVE_LEVEL", "IG_SPREAD", "HY_SPREAD",
    "CREDIT", "CREDIT_LEVEL", "IG_HY_SPREAD",
]


# ----------------------------- lin-alg helpers -----------------------------
def sym(M: np.ndarray) -> np.ndarray:
    return (M + M.T) / 2.0


def erank(M: np.ndarray) -> float:
    w = eigvalsh(sym(M))
    w = np.clip(w, 1e-12, None)
    return float((w.sum() ** 2) / (w ** 2).sum())


def top_share(M: np.ndarray) -> float:
    w = eigvalsh(sym(M))
    w = np.clip(w, 1e-12, None)
    return float(w.max() / w.sum())


def spec_rad(A: np.ndarray) -> float:
    return float(np.max(np.abs(eigvals(A))))


def S0(A: np.ndarray, Om: np.ndarray, N: int) -> np.ndarray:
    IA = inv(np.eye(N) - A)
    return IA @ Om @ IA.T


def make_layer_mask(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    N = len(labels)
    mask = np.zeros((N, N), dtype=bool)
    for L in LAYERS:
        ix = np.where(labels == L)[0]
        if len(ix):
            mask[np.ix_(ix, ix)] = True
    return mask


def offmass(M: np.ndarray, mask: np.ndarray) -> float:
    denom = np.sum(M ** 2)
    if denom <= 0:
        return float("nan")
    return float(np.sum(M[~mask] ** 2) / denom)


def avg_abs_corr(C: np.ndarray) -> float:
    d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    R = C / np.outer(d, d)
    iu = np.triu_indices_from(R, 1)
    return float(np.mean(np.abs(R[iu])))


# ----------------------------- estimator -----------------------------
def fit_var_ridge(X: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    W, N = X.shape
    Xm, Xp = X[:-1], X[1:]
    G = Xm.T @ Xm
    lam = c * np.trace(G) / N
    A = (Xp.T @ Xm) @ inv(G + lam * np.eye(N))
    resid = Xp - Xm @ A.T
    return A, np.cov(resid.T, bias=False)


def window_features(X: np.ndarray, layer_mask: np.ndarray, c: float) -> dict:
    """X: W x N standardized within-window layer-factor returns."""
    N = X.shape[1]
    A, Om = fit_var_ridge(X, c)
    r = spec_rad(A)
    safeguard_applied = False
    if r >= 1 - DELTA:
        A = A * ((1 - DELTA) / r)
        safeguard_applied = True
    S = S0(A, Om, N)
    G = np.cov(X.T, bias=False)
    return {
        "offmass_S": offmass(S, layer_mask),
        "offmass_G": offmass(G, layer_mask),
        "avg_corr": avg_abs_corr(G),
        "PC1_share": top_share(G),
        "erank_G": erank(G),
        "erank_S": erank(S),
        "erank_ratio": erank(G) / erank(S),
        "realized_vol": float(np.sqrt(np.mean(np.var(X, axis=0)))),
        "margin": 1 - spec_rad(A),
        "safeguard_applied": int(safeguard_applied),
    }


def factorize_window(win_panel: pd.DataFrame, col2layer: dict, k_per_layer: dict = K_PER_LAYER):
    """Build layer factors using ONLY this rolling window.

    This is the important anti-look-ahead step: PCs are refit within each window,
    not on the full sample.
    """
    F = []
    labels = []
    for L in LAYERS:
        sub = [c for c in win_panel.columns if col2layer.get(c) == L]
        if not sub:
            continue
        Z = win_panel[sub].to_numpy(dtype=float)
        mu = np.nanmean(Z, axis=0)
        sd = np.nanstd(Z, axis=0)
        Z = (Z - mu) / (sd + 1e-9)
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

        k = min(int(k_per_layer.get(L, Z.shape[1])), Z.shape[1])
        if Z.shape[1] > k:
            U, s, _ = np.linalg.svd(Z, full_matrices=False)
            Z = U[:, :k] * s[:k]
        for _ in range(Z.shape[1]):
            labels.append(L)
        F.append(Z)

    if not F:
        raise ValueError("No layer factors could be built; check columns.json layer map.")

    F = np.column_stack(F)
    labels = np.asarray(labels)
    mask = make_layer_mask(labels)
    return F, labels, mask


# ----------------------------- OLS helpers -----------------------------
def finite_regression_frame(df: pd.DataFrame, y_col: str, x_cols: list[str]) -> pd.DataFrame:
    cols = [y_col] + x_cols
    out = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    if len(out) <= len(x_cols) + 2:
        raise ValueError(f"Not enough finite rows for regression: {len(out)} rows, {len(x_cols)} controls.")
    return out


def ols_fit(y: np.ndarray, Xc: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    D = np.column_stack([np.ones(len(y)), Xc])
    beta, _, _, _ = np.linalg.lstsq(D, y, rcond=None)
    yhat = D @ beta
    res = y - yhat
    ss_res = np.sum(res ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return res, r2, beta


def ols_predict(beta: np.ndarray, Xc: np.ndarray) -> np.ndarray:
    D = np.column_stack([np.ones(len(Xc)), Xc])
    return D @ beta


# ----------------------------- data loading -----------------------------
def load_real(data_dir: str):
    """Expect:
       - panel.csv: date-indexed CSV of transformed return/change series.
       - columns.json: map from each panel column -> layer in {E,C,R,V}.
       Optional:
       - controls.csv: date-indexed level controls (e.g. VIX_LEVEL, MOVE_LEVEL,
         IG_SPREAD, HY_SPREAD). These are controls only, never LSP inputs.
    """
    data_path = Path(data_dir)
    panel_path = data_path / "panel.csv"
    map_path = data_path / "columns.json"
    if not panel_path.exists():
        raise FileNotFoundError(f"Missing {panel_path}")
    if not map_path.exists():
        raise FileNotFoundError(f"Missing {map_path}")

    panel = pd.read_csv(panel_path, parse_dates=[0], index_col=0).sort_index()
    with open(map_path, "r", encoding="utf-8") as fh:
        col2layer = json.load(fh)

    bad_layers = {c: L for c, L in col2layer.items() if L not in set(LAYERS)}
    if bad_layers:
        raise ValueError(f"columns.json contains non-frozen layers: {bad_layers}")

    mapped_cols = [c for c in panel.columns if c in col2layer]
    unmapped_cols = [c for c in panel.columns if c not in col2layer]
    if unmapped_cols:
        warnings.warn(f"Dropping unmapped panel columns: {unmapped_cols}")
    panel = panel[mapped_cols].apply(pd.to_numeric, errors="coerce")

    missing_layers = [L for L in LAYERS if not any(col2layer.get(c) == L for c in panel.columns)]
    if missing_layers:
        raise ValueError(f"Missing required layers in panel.csv/columns.json: {missing_layers}")

    # Stated missing-data policy: business-day align, ffill at most one business day,
    # exclude >5% missing series, then drop remaining missing rows.
    bidx = pd.bdate_range(panel.index.min(), panel.index.max())
    panel = panel.reindex(bidx).ffill(limit=1)
    miss_rate = panel.isna().mean()
    excluded = miss_rate[miss_rate > 0.05].index.tolist()
    if excluded:
        warnings.warn(f"Excluding >5% missing series: {excluded}")
        panel = panel.drop(columns=excluded)
        col2layer = {c: L for c, L in col2layer.items() if c in panel.columns}

    # Re-check layer coverage after exclusions. Without this guard a weak public
    # proxy panel could silently drop an entire layer and still produce numbers.
    post_missing_layers = [L for L in LAYERS if not any(col2layer.get(c) == L for c in panel.columns)]
    if post_missing_layers:
        raise ValueError(f"Missing required layers after missingness exclusions: {post_missing_layers}")

    panel = panel.dropna(axis=0, how="any")
    if len(panel) <= W_PRIMARY + 10:
        raise ValueError(f"Panel too short after cleaning: {len(panel)} rows.")

    controls = None
    ctrl_path = data_path / "controls.csv"
    if ctrl_path.exists():
        controls = pd.read_csv(ctrl_path, parse_dates=[0], index_col=0).sort_index()
        controls = controls.apply(pd.to_numeric, errors="coerce")
        keep = [c for c in controls.columns if c in OPTIONAL_CONTROL_NAMES]
        dropped = [c for c in controls.columns if c not in keep]
        if dropped:
            warnings.warn(f"Dropping unregistered optional controls: {dropped}")
        controls = controls[keep].reindex(panel.index).ffill(limit=1)
    return panel, col2layer, controls, excluded


# ----------------------------- synthetic dry-run data -----------------------------
def make_synthetic(seed: int = 11):
    """Daily 2004-2024 placeholder panel with calm regime + injected synchronization
    episodes. FOR PIPELINE DEMONSTRATION ONLY."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2004-01-01", "2024-12-31")
    T = len(dates)
    dims = {"E": 8, "C": 4, "R": 4, "V": 3}
    cols, col2layer = [], {}
    for L, d in dims.items():
        for j in range(d):
            nm = f"{L}{j+1}"
            cols.append(nm)
            col2layer[nm] = L
    N = len(cols)

    u = np.zeros(N)
    off = 0
    for _, d in dims.items():
        u[off:off+d] = 1 / np.sqrt(d)
        off += d
    u = u / np.linalg.norm(u)

    base = 0.85
    A = np.zeros((N, N))
    off = 0
    for _, d in dims.items():
        v = np.zeros(N)
        v[off:off+d] = rng.standard_normal(d)
        v /= np.linalg.norm(v)
        A += base * np.outer(v, v)
        off += d

    def sync_weight(t: int) -> float:
        wt = 0.0
        for onset in ["2008-09-15", "2018-02-05", "2022-06-13"]:
            o = dates.get_indexer([pd.Timestamp(onset)], method="nearest")[0]
            wt = max(wt, np.exp(-((t - o) / 90) ** 2) if t <= o + 60
                     else np.exp(-((t - o) / 120) ** 2) * 0.6)
        return min(wt, 0.9)

    covid = dates.get_indexer([pd.Timestamp("2020-02-20")], method="nearest")[0]
    X = np.zeros((T, N))
    x = np.zeros(N)
    for t in range(T):
        a = sync_weight(t)
        At = (1 - a) * A + a * (0.95 * np.outer(u, u))
        Om = np.eye(N) * 0.04 + 0.02 * np.outer(u, u)
        L = np.linalg.cholesky(Om + 1e-9 * np.eye(N))
        x = At @ x + L @ rng.standard_normal(N)
        if abs(t - covid) <= 3:
            x = x + (3.0 if t == covid else 1.0) * rng.standard_normal(N) * 0.5
        X[t] = x

    panel = pd.DataFrame(X * 0.01, index=dates, columns=cols)
    return panel, col2layer, None, []


# ----------------------------- rolling computation -----------------------------
def _factorize_window_np(Xwin: np.ndarray, layer_indices: dict[str, np.ndarray],
                         k_per_layer: dict = K_PER_LAYER):
    """Fast within-window factor construction from a pre-extracted numpy panel."""
    F = []
    labels = []
    for L in LAYERS:
        idx = layer_indices.get(L)
        if idx is None or len(idx) == 0:
            continue
        Z = Xwin[:, idx]
        mu = np.nanmean(Z, axis=0)
        sd = np.nanstd(Z, axis=0)
        Z = (Z - mu) / (sd + 1e-9)
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

        k = min(int(k_per_layer.get(L, Z.shape[1])), Z.shape[1])
        if Z.shape[1] > k:
            U, s, _ = np.linalg.svd(Z, full_matrices=False)
            Z = U[:, :k] * s[:k]
        F.append(Z)
        labels.extend([L] * Z.shape[1])

    if not F:
        raise ValueError("No layer factors could be built; check columns.json layer map.")

    F = np.column_stack(F)
    labels = np.asarray(labels)
    return F, labels, make_layer_mask(labels)


def rolling(panel: pd.DataFrame, col2layer: dict, c: float, W: int = W_PRIMARY) -> pd.DataFrame:
    """Daily rolling Stage-4A feature series.

    Uses within-window PCA but avoids pandas slicing inside the hot loop.
    """
    arr = panel.to_numpy(dtype=float)
    cols = list(panel.columns)
    layer_indices = {
        L: np.asarray([i for i, col in enumerate(cols) if col2layer.get(col) == L], dtype=int)
        for L in LAYERS
    }

    rows = []
    n_factors = None
    for t in range(W, len(arr)):
        Xwin = arr[t-W:t, :]
        F, labels, mask = _factorize_window_np(Xwin, layer_indices, K_PER_LAYER)
        if n_factors is None:
            n_factors = F.shape[1]
        elif F.shape[1] != n_factors:
            raise ValueError("Factor dimension changed across windows; check layer coverage/missingness.")

        F = (F - F.mean(axis=0)) / (F.std(axis=0) + 1e-9)
        feat = window_features(F, mask, c)
        feat["date"] = panel.index[t]
        feat["n_factors"] = int(F.shape[1])
        rows.append(feat)

    R = pd.DataFrame(rows).set_index("date")
    R.attrs["n_factors"] = int(n_factors or 0)
    return R


def attach_optional_controls(R: pd.DataFrame, controls: pd.DataFrame | None) -> list[str]:
    if controls is None or controls.empty:
        return []
    C = controls.reindex(R.index).ffill(limit=1)
    added = []
    for col in C.columns:
        if col in OPTIONAL_CONTROL_NAMES:
            new_col = f"CTRL_{col}"
            R[new_col] = C[col].values
            added.append(new_col)
    return added


def select_ridge_on_calm(cal_panel: pd.DataFrame, col2layer: dict, ctrl_cols: list[str],
                         controls: pd.DataFrame | None = None) -> tuple[float, dict]:
    """Select c by minimizing lag-1 autocorrelation of the orthogonality residual
    on the calm calibration window only."""
    best_c, best_score = RIDGE_GRID[0], np.inf
    detail = {}
    for c in RIDGE_GRID:
        r = rolling(cal_panel, col2layer, c)
        opt = attach_optional_controls(r, controls.reindex(r.index) if controls is not None else None)
        active_ctrl = BASE_CTRL_COLS + opt
        if len(r) < 30:
            continue
        try:
            frame = finite_regression_frame(r, "offmass_S", active_ctrl)
            res, r2, _ = ols_fit(frame["offmass_S"].to_numpy(), frame[active_ctrl].to_numpy())
            ac = pd.Series(res, index=frame.index).autocorr(lag=1)
            score = abs(float(ac)) if pd.notna(ac) else np.inf
            detail[str(c)] = {"abs_resid_autocorr_lag1": round(score, 6), "calm_R2": round(r2, 6)}
            if score < best_score:
                best_score, best_c = score, c
        except Exception as exc:
            detail[str(c)] = {"error": str(exc)}
    return best_c, detail


def make_timeline_plot(R: pd.DataFrame, out_path: Path, tag: str):
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(R.index, R["HS"], linewidth=1.0, label="HS = z(offmass_S)-z(offmass_G)")
        for name, onset in CRISES.items():
            ax.axvline(pd.Timestamp(onset), linestyle="--", linewidth=0.9)
            ax.text(pd.Timestamp(onset), ax.get_ylim()[1], name, rotation=90,
                    va="top", ha="right", fontsize=8)
        ax.axhline(0, linewidth=0.8)
        ax.set_title(f"LSP Stage 4A timeline ({tag})")
        ax.set_ylabel("Hidden synchronization score")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
    except Exception as exc:
        warnings.warn(f"Could not save timeline plot: {exc}")


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="Directory containing panel.csv + columns.json; optional controls.csv.")
    ap.add_argument("--synthetic", action="store_true", help="Run synthetic dry-run. Default if --data is omitted.")
    ap.add_argument("--out", default=".", help="Output directory.")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    REAL = args.data is not None
    if REAL:
        panel, col2layer, controls, excluded = load_real(args.data)
        tag = "REAL"
    else:
        panel, col2layer, controls, excluded = make_synthetic()
        tag = "SYNTHETIC-DRYRUN"

    print(f"[{tag}] panel: {panel.shape[0]} dates x {panel.shape[1]} series "
          f"({panel.index.min().date()}..{panel.index.max().date()})")

    cal_panel = panel.loc[CALM_CALIB[0]:CALM_CALIB[1]]
    if len(cal_panel) <= W_PRIMARY + 30:
        raise ValueError(f"Calibration window too short after cleaning: {len(cal_panel)} rows.")

    c_star, ridge_detail = select_ridge_on_calm(cal_panel, col2layer, BASE_CTRL_COLS, controls)
    print(f"[{tag}] ridge c* (calm residual-autocorr-selected) = {c_star}")

    R = rolling(panel, col2layer, c_star)
    optional_ctrl_cols = attach_optional_controls(R, controls)
    ctrl_cols = BASE_CTRL_COLS + optional_ctrl_cols

    calm = R.loc[CALM_CALIB[0]:CALM_CALIB[1]]
    reg_frame = finite_regression_frame(calm, "offmass_S", ctrl_cols)
    calm_res, r2, beta = ols_fit(reg_frame["offmass_S"].to_numpy(), reg_frame[ctrl_cols].to_numpy())
    resid_std = float(np.std(calm_res))

    full_frame = R[ctrl_cols].replace([np.inf, -np.inf], np.nan)
    full_resid = np.full(len(R), np.nan)
    ok = full_frame.notna().all(axis=1).to_numpy()
    full_resid[ok] = R["offmass_S"].to_numpy()[ok] - ols_predict(beta, full_frame.loc[ok, ctrl_cols].to_numpy())
    R["resid_offmass_S"] = full_resid

    calm_offS_mean = calm["offmass_S"].mean()
    calm_offS_std = calm["offmass_S"].std() + 1e-9
    calm_offG_mean = calm["offmass_G"].mean()
    calm_offG_std = calm["offmass_G"].std() + 1e-9
    R["HS"] = ((R["offmass_S"] - calm_offS_mean) / calm_offS_std
               - (R["offmass_G"] - calm_offG_mean) / calm_offG_std)

    HS_calm = R.loc[CALM_CALIB[0]:CALM_CALIB[1], "HS"]
    resid_high = float(np.nanpercentile(calm_res, 95))
    HS_high = float(np.nanpercentile(HS_calm, 95))
    margin_thin = float(np.nanpercentile(calm["margin"], 10))

    out = {
        "meta": {
            "tag": tag,
            "c_star": c_star,
            "ridge_selection": ridge_detail,
            "W": W_PRIMARY,
            "n_factors": int(R.attrs.get("n_factors", 0)),
            "input_series": int(panel.shape[1]),
            "clean_sample_start": str(panel.index.min().date()),
            "clean_sample_end": str(panel.index.max().date()),
            "layer_input_counts": {L: int(sum(1 for c in panel.columns if col2layer.get(c) == L)) for L in LAYERS},
            "calib": CALM_CALIB,
            "holdout": HOLDOUT,
            "excluded_series_gt_5pct_missing": excluded,
            "controls_used": ctrl_cols,
        },
        "test1_nonvacuous": {
            "R2_offmassS_on_controls": round(r2, 3),
            "residual_std": round(resid_std, 4),
            "interpretation": "R2 well below 1 and stable residual => non-redundant; R2~1 => KILL",
        },
        "thresholds": {
            "resid_offmassS_95": round(resid_high, 4),
            "HS_high_95": round(HS_high, 3),
            "margin_thin_10": round(margin_thin, 4),
        },
    }

    fp = []
    for s, e in CALM_HOLD:
        seg = R.loc[s:e]
        if len(seg):
            fp.append(float((seg["HS"] > HS_high).mean()))
    calm_fp_mean = float(np.mean(fp)) if fp else float("nan")
    out["test2_calm_FP"] = {
        "per_window": [round(x, 3) for x in fp],
        "mean": round(calm_fp_mean, 3) if np.isfinite(calm_fp_mean) else None,
        "target": "<0.05",
    }

    ev = {}
    for nm, onset in CRISES.items():
        o = pd.Timestamp(onset)
        pre = R.loc[o - pd.Timedelta(days=120): o - pd.Timedelta(days=5)]
        at = R.loc[o - pd.Timedelta(days=5): o + pd.Timedelta(days=30)]
        ev[nm] = {
            "pre_event_HS_max": round(float(pre["HS"].max()), 2) if len(pre) else None,
            "pre_event_HS_frac_high": round(float((pre["HS"] > HS_high).mean()), 3) if len(pre) else None,
            "coincident_HS_max": round(float(at["HS"].max()), 2) if len(at) else None,
            "coincident_offmassS": round(float(at["offmass_S"].max()), 3) if len(at) else None,
        }
    out["test345_crises"] = ev
    out["test4_COVID_note"] = "success = NO sustained pre-event HS before COVID; coincident spike allowed"

    bc = {}
    for c in ["offmass_G", "avg_corr", "PC1_share", "realized_vol", "erank_ratio"] + optional_ctrl_cols:
        bc[c] = round(float(R["HS"].corr(R[c])), 3) if c in R.columns else None
    out["test6_baseline_corr"] = bc

    nonvac = bool(r2 < 0.9 and resid_std > 1e-8)
    calm_ok = bool(np.isfinite(calm_fp_mean) and calm_fp_mean < 0.05)
    covid_pre_frac = ev.get("COVID", {}).get("pre_event_HS_frac_high")
    covid_clean = bool(covid_pre_frac is not None and covid_pre_frac < 0.05)

    if not nonvac:
        decision = "RED"
    elif not calm_ok:
        decision = "RED"
    elif not covid_clean:
        decision = "RED"
    else:
        decision = "GREEN"

    out["go_nogo"] = {
        "decision": decision,
        "nonvacuous": nonvac,
        "calm_controlled": calm_ok,
        "covid_negative_control_clean": covid_clean,
        "note": ("SYNTHETIC DRY RUN — mechanics only, NOT a real-data verdict"
                 if not REAL else "real-data verdict under the frozen Stage-4A protocol"),
    }

    stem = "lsp_stage4a"
    results_path = out_dir / f"{stem}_results.json"
    series_path = out_dir / f"{stem}_series.csv"
    fig_path = out_dir / f"fig_stage4a_timeline_{'DRYRUN' if not REAL else 'REAL'}.png"

    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)
    R.to_csv(series_path)
    make_timeline_plot(R, fig_path, tag)

    print(json.dumps(out, indent=2, default=str))
    print(f"\n[{tag}] saved -> {results_path} , {series_path} , {fig_path}")
    return R, out


if __name__ == "__main__":
    main()
