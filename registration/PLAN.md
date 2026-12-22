# Layer Synchronization Pressure
### Phase 4A — Pre-Registration: Real-Data Non-Vacuousness Test

*This is a **new pre-registration**. It is not a continuation of the Stage 3 protocol and it does not retroactively reinterpret Stage 3. Stage 3 was scored YELLOW: the matched-$\Gamma(0)$ construction passed at the population level, the synchronization object was recoverable out-of-sample, but the **pre-registered primary statistic — the effective-rank ratio $\operatorname{erank}(\hat\Gamma)/\operatorname{erank}(\hat S)$ — underperformed in finite samples** (AUC 0.737 at $W=200$), while the theoretically-anticipated **delocalization statistic, the off-block mass of $\hat S(0)$, recovered the separation (AUC 0.996)**. Stage 4A therefore changes the primary statistic before touching real data and freezes a fresh protocol around it. The change is made because the holdout exposed the erank ratio as finite-sample fragile and the delocalization statistic as the stable carrier of the same zero-frequency object — not to manufacture a Stage-3 success.*

*Stage 4A uses real data. It is **not** an alpha test, makes **no** crisis-prediction claim, and makes **no** source-attribution claim (source attribution was the LCP hypothesis, already falsified). It asks one question: is the zero-frequency geometry **non-vacuous** in real markets, or is it just contemporaneous correlation/PCA wearing a long-run disguise?*

---

## Orientation: what Stage 4A is, and the one number it turns on

Stage 2 proved that two systems can share $\Gamma(0)$ — hence share every contemporaneous correlation, PCA, volatility, and covariance-rank statistic — while differing in the long-run covariance $S(0)=(I-A)^{-1}\Omega(I-A)^{-\top}$. Stage 3 showed, synthetically, that a finite-sample estimator can *recover* that difference, and that the stable carrier is the **off-block (cross-layer) mass of $\hat S(0)$**, written $\operatorname{offmass}_S$. Stage 3 also delivered a methodological warning that defines Stage 4A: the matched-$\Gamma(0)$ cleanliness is a *population* property that **leaks under estimation** — in finite samples a near-unit-root slow mode contaminates the sample covariance, so a lag-0 statistic was not at chance. The mirror of that warning in real data is the entire risk of the program:

> In real markets, $\operatorname{offmass}_S$ might be almost entirely a deterministic function of contemporaneous correlation / PCA. If so, LSP is low-frequency correlation renamed, and the program ends here.

Stage 4A is the test of that single possibility. The primary object is the part of $\operatorname{offmass}_S$ that survives projecting out everything $\Gamma(0)$ can see:
$$\boxed{\ \operatorname{resid\_offmass}_S \;=\; \operatorname{offmass}_S \;-\; \widehat{\mathbb E}\big[\operatorname{offmass}_S \,\big|\, \operatorname{offmass}_\Gamma,\ \overline{\operatorname{corr}},\ \mathrm{PC1}_\Gamma,\ \mathrm{rvol},\ (\text{VIX, MOVE, credit})\big]\ }$$
If this residual has stable, non-degenerate variation in real calm data, LSP is non-vacuous and proceeds. If $\operatorname{offmass}_S$ is explained ($R^2\!\to\!1$) by the lag-0 controls, it does not.

---

## SECTION 0 — Claim Ledger (carried and updated)

Statuses: **T2** theorem from Stage 2 (population-verified); **S3** synthetic Stage-3 result; **R4** real-data Stage-4A claim under test; **RH** future real-data hypothesis (post-4A); **SP** speculation. No Stage 4A result may claim alpha, crisis prediction, or source attribution.

| # | Claim | Status entering 4A | Stage-4A evidence needed | Kill-switch |
|---|---|---|---|---|
| 1 | $\Gamma(0)$ can be identical while $S(0)$ differs | **T2 / population verified** | — (settled) | — |
| 2 | LSP is not reducible to lag-zero covariance | **S3: strong synthetic support** | **the central 4A test** — residual variance of $\operatorname{offmass}_S$ after lag-0 controls, in real calm data | $R^2(\operatorname{offmass}_S \mid \text{lag-0 controls})\to 1$ → **RED, LSP is renamed PCA** |
| 3 | The erank ratio is the best statistic | **S3: failed / revised** | — (demoted to control) | — |
| 4 | $S(0)$-delocalization estimates hidden synchronization | **S3: passed synthetic holdout** | non-degenerate $\operatorname{resid\_offmass}_S$; controlled calm false positives | residual collapses / calm false positives dominate |
| 5 | Margin gate separates dangerous from benign $S(0)$ concentration | **S3: passed** | descriptive in real data; margin distribution sane | margin uninformative on real operators |
| 6 | Hidden synchronization leads static metrics | **S3: promising (mechanism)** | descriptive crisis behavior; HS not merely coincident with correlation | HS moves only with correlation/PC1 → no distinct content |
| 7 | LSP produces real alpha | **not established** | — (explicitly outside 4A) | — |
| 8 | LSP should proceed to real data | **yes — via this new 4A pre-registration** | this document | — |
| 9 | In real calm data, $\operatorname{offmass}_S$ carries variation orthogonal to $\Gamma(0)$ metrics | **R4 — under test** | Test 1 (orthogonality regression) | $R^2\to1$ → RED |
| 10 | LSP is silent before genuinely exogenous shocks (COVID) | **T2 (Thm 6) → R4** | Test 4 — no sustained pre-COVID HS; coincident allowed | sustained pre-COVID HS → false-precursor, fails Thm 6 in practice |
| 11 | LSP carries content beyond the VIX–MOVE–credit complex | **SP** | Test 6 baseline comparison (descriptive in 4A) | fully spanned by VIX/MOVE/credit → no incremental object |

The decisive claim is #2/#9: non-vacuousness in real calm data. Everything else is descriptive or deferred.

---

## SECTION 1 — Objective and Primary Question

**Objective.** Determine whether zero-frequency delocalization, computed from $\hat S(0)$ on real multi-layer market data, carries information orthogonal to contemporaneous covariance, correlation, and PCA — in real **calm** data first (the clean test), and descriptively across real **crisis** data.

**Primary question.** In real calm windows, does $\operatorname{offmass}_S$ retain stable variation after controlling for $\operatorname{offmass}_\Gamma$, average correlation, $\mathrm{PC1}$ share of $\Gamma$, realized volatility, and (where available) the VIX/MOVE/credit complex?

**Primary kill-switch.** If $\operatorname{offmass}_S$ is almost entirely explained by the lag-0 controls ($R^2$ near 1, residual variance negligible), LSP is low-frequency correlation/PCA and the program stops (RED).

**Out of scope (explicitly).** No alpha claim; no trading strategy; no crisis prediction; no source attribution. Crisis windows are read descriptively except where a test is pre-registered as pass/fail (Tests 2 and 4).

---

## SECTION 2 — Data Dictionary

Daily business-day data, target sample **2004-01-01 to 2024-12-31** (the 2004 start gives a pre-GFC run-in; the GFC, Volmageddon-2018, COVID-2020, and the 2022 rates regime all fall inside). Each series is transformed to a stationary daily return or change, then per-window standardized by the estimator. Four layers:

| Layer | Content | Representative series (publicly constructible) | Transform |
|---|---|---|---|
| **E** equities | broad + sector equity | S&P 500 and sector returns (e.g. SPX, and sector ETFs XLK/XLF/XLE/XLV/XLY/XLP/XLI/XLU/XLB), Russell 2000, Nasdaq-100 | daily log return |
| **C** credit | corporate credit risk | IG and HY option-adjusted spreads (FRED `BAMLC0A0CM`, `BAMLH0A0HYM2`), CDX IG/HY where available; credit-ETF returns (LQD, HYG, JNK) as proxies | daily change (spreads, bp) / log return (ETFs) |
| **R** rates | term structure | constant-maturity Treasury yields 2y/5y/10y/30y (FRED `DGS2`/`DGS5`/`DGS10`/`DGS30`); Treasury-ETF returns (SHY/IEF/TLT) as proxies | daily yield change (bp) / log return |
| **V** vol / options | volatility complex | VIX, VVIX, MOVE (rates implied vol); optionally a credit-vol proxy | daily change of level |

**External controls (optional but pre-registered if available):** VIX level, MOVE level, IG/HY spread level — used only as *controls* in the orthogonality regression and the baseline comparison, never as part of the LSP statistic.

**Harness interface.** The estimator reads a directory containing `panel.csv` (a date-indexed CSV; first column dates, remaining columns the transformed series) and `columns.json` (a map from each column name to its layer in `{E,C,R,V}`). This decouples the protocol from any one data vendor: any source that yields the series above, assembled into `panel.csv` + `columns.json`, runs unchanged. Missing days are forward-filled at most one business day, then dropped; series with $>5\%$ missing over the sample are excluded and the exclusion logged.

**Layer dimensionality.** To keep the VAR estimable at $W=252$, each layer is reduced to its top-$k$ principal components per rolling window: default $k_E{=}4,\ k_C{=}3,\ k_R{=}3,\ k_V{=}2$ (total $N{=}12$), refit each window (PCs are *within-layer*, so off-block mass remains a clean cross-layer quantity). These $k$ are frozen here.

---

## SECTION 3 — Rolling Estimator Specification (frozen)

Identical in form to the validated Stage-3 estimator, with the primary statistic corrected. Rolling window $W=252$ trading days (primary; Stage 3 showed rank diagnostics need $W\ge252$, and $\operatorname{offmass}_S$ is sample-efficient). For each window:

1. **Layer factors.** Within-window, standardize each series and reduce each layer to its top-$k$ PCs (Section 2). Stack into $Z\in\mathbb R^{W\times N}$, with a fixed column→layer block structure.
2. **Ridge VAR(1).** $\hat A=(Z_+^\top Z_-)(Z_-^\top Z_-+\lambda I)^{-1}$, $\lambda=c\cdot\operatorname{tr}(Z_-^\top Z_-)/N$. The ridge coefficient $c$ is selected **only on the calm calibration window** from the frozen grid $\{0.01,0.03,0.1,0.3,1.0\}$ (criterion: most stable fit, minimizing lag-1 autocorrelation of the residual of the primary statistic), then frozen for holdout.
3. **Innovation covariance.** $\hat\Omega=\widehat{\operatorname{Cov}}(\hat\varepsilon)$ from ridge residuals.
4. **Long-run covariance.** $\hat S(0)=(I-\hat A)^{-1}\hat\Omega(I-\hat A)^{-\top}$ with spectral safeguard: if $\rho(\hat A)\ge1-\delta$ ($\delta=0.02$) rescale $\hat A\leftarrow\hat A(1-\delta)/\rho(\hat A)$; safeguard frequency reported.
5. **Contemporaneous covariance.** $\hat\Gamma(0)=$ sample covariance of $Z$ in the window (what correlation/PCA actually see).

The estimator emits, per window: the primary $\operatorname{offmass}_S$, the controls, the demoted $\operatorname{erank}$ ratio, and the margin — defined next.

---

## SECTION 4 — Primary Statistic, Controls, and the Orthogonality Regression

**Primary statistic.** The off-block (cross-layer) Frobenius mass of the estimated long-run covariance,
$$\operatorname{offmass}_S=\frac{\big\|\hat S(0)-\operatorname{bd}\hat S(0)\big\|_F^2}{\big\|\hat S(0)\big\|_F^2},$$
where $\operatorname{bd}(\cdot)$ keeps only the within-layer ($E,C,R,V$) diagonal blocks. This is the Stage-2 Candidate-B/C delocalization object and the Stage-3 holdout winner (AUC 0.996). It measures how much of the long-run covariance lives *across* layers — the geometric signature of synchronization.

**Controls (lag-0 and amplitude).** $\operatorname{offmass}_\Gamma$ (the same off-block mass computed on $\hat\Gamma(0)$ — the lag-0 twin of the primary, and the most important control); average absolute correlation; $\mathrm{PC1}$ share of $\hat\Gamma(0)$; effective rank of $\hat\Gamma(0)$; realized volatility; and, where available, VIX, MOVE, and IG/HY spread levels.

**Demoted statistic (control only).** The Stage-3 primary $\operatorname{erank}(\hat\Gamma)/\operatorname{erank}(\hat S)$ is computed and reported as a control and consistency check; it is **never** the Stage-4A primary.

**Hidden synchronization.** $\operatorname{HS}_t=z(\operatorname{offmass}_S)_t-z(\operatorname{offmass}_\Gamma)_t$, each standardized on the calm calibration window — the long-run delocalization in excess of its lag-0 twin.

**Orthogonality regression (the central test).** Regress the primary on the controls and keep the residual:
$$\operatorname{offmass}_S=\beta_0+\beta_1\operatorname{offmass}_\Gamma+\beta_2\overline{\operatorname{corr}}+\beta_3\mathrm{PC1}_\Gamma+\beta_4\mathrm{rvol}+(\beta_5\mathrm{VIX}+\beta_6\mathrm{MOVE}+\beta_7\mathrm{credit})+\operatorname{resid\_offmass}_S.$$
The residual $\operatorname{resid\_offmass}_S$ is the part of long-run delocalization that contemporaneous covariance, correlation, PCA, volatility, and the vol/credit complex cannot reconstruct. Its existence and stability is the question of the entire program. The regression is fit on the calm calibration window; its $R^2$ and residual are the Test-1 outputs.

**Margin (descriptive gate).** $\operatorname{margin}_t=1-\rho(\hat A_t)$, reported as the Theorem-5 danger axis. Stage 3 showed ridge biases this upward; Stage 4A treats it descriptively (distribution and crisis behavior) rather than as a hard binary, pending the Stage-4B continuous-margin work.

---

## SECTION 5 — Calibration and Frozen Thresholds

**Calibration window (calm):** 2013-01-01 to 2014-12-31 (low-VIX, no systemic event), optionally extended with 2004–2006 if data quality permits — used only to fit the orthogonality regression, select the ridge $c$, and freeze thresholds. **Holdout:** 2007-01-01 to 2024-12-31 **excluding** the calibration window. Additional pre-designated *calm holdout* segments for the false-positive test: 2015-H2–2017-H1, 2019-Q2–Q4, 2023-H2–2024-H1.

Thresholds, evaluated only on calm calibration and frozen:
1. `resid_offmassS_high` $=$ 95th percentile of calm $\operatorname{resid\_offmass}_S$.
2. `HS_high` $=$ 95th percentile of calm $\operatorname{HS}$.
3. `margin_thin` $=$ 10th percentile of calm margin (descriptive).

These are frozen before any holdout window is examined.

---

## SECTION 6 — Tests

| # | Test | What it asks | Success / reading | Kill-switch |
|---|---|---|---|---|
| 1 | **Non-vacuousness (calm)** | does $\operatorname{offmass}_S$ retain residual variance after lag-0 controls? | $R^2$ well below 1 **and** $\operatorname{resid\_offmass}_S$ has stable, non-degenerate variation | $R^2\to1$ / residual negligible → **RED, LSP = low-freq PCA** |
| 2 | **Calm false positive** | how often does HS fire in holdout calm periods? | sustained-high-HS rate $<5\%$ | false positives dominate → RED |
| 3 | **Crisis behavior** (descriptive) | do crisis windows show elevated $\operatorname{offmass}_S$/HS *when synchronization is present*? | descriptive; elevation co-located with known synchronization-type stress | (descriptive — no pass/fail) |
| 4 | **COVID negative control** | is there sustained *pre-event* hidden synchronization before COVID onset? | success $=$ **no** sustained pre-event HS; coincident spike allowed (Thm 6 in practice) | sustained pre-COVID HS → false-precursor, contradicts jump-impossibility |
| 5 | **Volmageddon / 2022 / GFC** (descriptive) | does HS rise before or during known synchronization-type stress? | descriptive timeline; reported, not scored | (descriptive unless re-pre-registered) |
| 6 | **Baseline comparison** | is HS distinct from avg-corr, PC1, rvol, VIX, MOVE, credit? | HS not collinear with any single baseline; carries distinct variation | spanned by baselines → no incremental object |

Tests 1, 2, 4 are pass/fail; Tests 3, 5, 6 are descriptive (Test 6 quantitative but not scored). The asymmetry is deliberate: the program's credibility rests on non-vacuousness (1) and clean controls (2, 4), not on reading crises favorably.

The COVID test (4) inherits Stage 2's Theorem 6 and SCP's posture (COVID was treated as coincident, not predicted). A genuinely exogenous shock must show no causal precursor in any $\mathcal F_{t^-}$-measurable statistic; LSP claiming a pre-COVID synchronization signal would be a failure, not a success. Volmageddon and the 2022 rates regime are the candidate *endogenous* synchronization episodes (the SCP program detected Volmageddon); the GFC is the SCP miss, included to see whether the cross-layer long-run object reveals anything the equity-only SCP operator could not.

---

## SECTION 7 — Baseline Comparison

HS and $\operatorname{resid\_offmass}_S$ are compared, over the full holdout, against: average correlation, $\mathrm{PC1}$ share, realized volatility, VIX, IG/HY credit spreads, MOVE, and the demoted $\operatorname{erank}$ ratio. Reported as a correlation table and as overlaid timelines (the crisis-timeline figure). The comparison is descriptive in Stage 4A: it characterizes how much of HS is already in the market's own forward objects (especially MOVE and the variance-risk-premium-laden VIX), foreshadowing the eventual incremental-information question (claim #11) without settling it.

---

## SECTION 8 — Go / No-Go Decision

- **GREEN** — $\operatorname{offmass}_S$ is **not** reducible to $\Gamma$-based metrics (Test 1 residual stable, $R^2$ well below 1), calm false positives controlled (Test 2 $<5\%$), and crisis windows show plausible synchronization behavior (Test 3 descriptive, COVID clean per Test 4). Proceed to alpha-stage testing (Stage 4B/5) under a further new pre-registration.
- **YELLOW** — $\operatorname{offmass}_S$ is non-redundant (Test 1 passes) but crisis behavior is weak or mostly coincident with correlation, or the baseline comparison shows HS largely spanned by MOVE/VIX/credit. Continue descriptively; do not advance to alpha.
- **RED** — $\operatorname{offmass}_S$ is fully explained by $\Gamma$/correlation/PCA (Test 1 $R^2\to1$), or calm false positives dominate (Test 2). Stop the program: LSP is low-frequency correlation renamed.

The decision is applied mechanically to the holdout outputs.

---

## SECTION 9 — Outputs, Reproducibility, and Execution Status

**Deliverables.** (1) this pre-registration; (2) the data dictionary (Section 2); (3) the rolling estimator (Sections 3–4, implemented in `lsp_stage4a_harness.py`); (4) the orthogonality regression (Section 4); (5) the calm false-positive table (Test 2); (6) crisis-timeline plots (Test 5); (7) the baseline comparison (Section 7); (8) the go/no-go decision (Section 8).

**Reproducibility.** A single harness builds layer factors, selects the ridge on calm, computes the rolling series, fits the orthogonality regression, freezes thresholds, runs Tests 1–6, and emits a results JSON plus the per-window series CSV. Real execution: `python3 lsp_stage4a_harness.py --data <dir>` where `<dir>` holds `panel.csv` + `columns.json` per Section 2.

**Execution status (stated plainly).** Stage 4A requires real multi-layer market data (equities, credit, rates, vol) spanning 2004–2024. That data is **not** available in the current environment, and no result here should be read as a real-data outcome. To make the protocol auditable before real execution, the harness was run in a clearly-labelled **synthetic dry-run** mode on placeholder data shaped like the real panels (daily 2004–2024, $E/C/R/V$ factors, with injected synchronization episodes and a coincident-only COVID jump). The dry run confirms the pipeline is correct end-to-end — it selects a ridge, fits the orthogonality regression (the regression $R^2$ and residual are produced), freezes the three thresholds, runs all six tests, draws the crisis timeline, and renders a mechanical go/no-go — and it shows exactly the output format real execution will produce. The dry-run numbers are mechanics only and carry no inference about real markets. Real execution proceeds the moment a conforming `panel.csv` + `columns.json` is supplied.

---

## SECTION 10 — Final Pre-Registration Statement

This Stage 4A protocol is frozen before any real holdout window is examined. The primary statistic is the off-block mass of $\hat S(0)$; the Stage-3 erank ratio is demoted to a control. The orthogonality regression, the thresholds, the calm/holdout split, the six tests, and the go/no-go logic are fixed above and will not be altered in light of holdout results. The change of primary statistic relative to Stage 3 is recorded as a deliberate, holdout-driven correction (the erank ratio was finite-sample fragile; the delocalization statistic was the theoretically-anticipated stable carrier), and Stage 4A is consequently a new pre-registration, not a retroactive Stage-3 success. Stage 4A asks only whether zero-frequency delocalization is non-vacuous in real data — orthogonal to contemporaneous correlation and PCA. Real-data alpha, trading strategies, crisis prediction, and source attribution are explicitly outside Stage 4A.

> **The synthetic stage proved that $S(0)$-geometry contains recoverable information not present in $\Gamma(0)$. Stage 4A asks the only question that remains before any claim of value: does real data contain that same extra $S(0)$ geometry, or is it just correlation and PCA?**
