# Zero-frequency geometry: how far can the long run be from one day?

Risk measures built on daily correlations look at how markets move on the same day. Markets can also be linked
through moves that build up over the following days, and that link lives in the long-run covariance. For a
first-order vector autoregression the paper shows that one number decides how far the long run can be from one
day: the predictability ρ, the largest correlation between the return of any portfolio today and of any portfolio
yesterday. Every long-run variance lies between (1−ρ)/(1+ρ) and (1+ρ)/(1−ρ) times the daily one, and models with
predictability at most ρ reach everything in that range. It then looks for such a link between U.S. equities, credit, interest rates and volatility from
2007 to 2024. The test planned in advance failed, and a second test finds no reliable link.

![Three panels. a: long-run covariance matrices of random autoregressions with predictability one third, drawn as ellipses, all lie between half and twice the daily covariance. b: the range of long-run correlation open to each daily correlation, for three values of predictability. c: the smallest and largest variance of returns over h days, per day, relative to the daily variance.](figures/principle.png)

The paper is [paper/main.pdf](paper/main.pdf), version 2.0, December 2026. It has not been peer reviewed.

## Results

| | Result |
|---|---|
| Theorem 1 | The long-run covariance lies between (1−ρ)/(1+ρ) and (1+ρ)/(1−ρ) times the same-day one; every matrix in the range occurs with predictability at most ρ, and the reversible model has the smallest ρ. For Gaussian noise the two factors also follow from a bound for Markov chains (Peligrad, 2012). |
| Corollary 1 | With no limit on ρ, any same-day and long-run covariance can occur together. |
| Corollaries 2–4 | Sharp bounds on long-run correlations and hedge ratios, and a bound on the share of long-run covariance between markets. |
| Theorem 2, Proposition 1 | Sharp bounds at every return horizon, and a version for longer memory. |

## Data

| | Real data | When nothing is there |
|---|---|---|
| Planned test: false alarms in calm periods (limit 5%) | 17% on average, failed | 14% at the median, fails two times in three |
| Planned test: early signal before four crises | none | |
| Sign-flip test: long-run minus same-day share | 0.037 | 0.028 on average, p = 0.19 |

- The estimated predictability is biased upward by noise and too large to rule a link out (post hoc; Table 2).
- In simulations with no link, the sign-flip test rejects 5% of the time. A planted link with a true difference of 0.042 is
  found in 96% of samples, one of 0.007 in 20%.
- Only the pair credit and rates stands out (adjusted p = 0.03). Bond funds with slow prices can produce that.

## Limits

- Every analysis of the market data other than the planned test was chosen after that test failed, on the same data.
  None is a registered result.
- The plan was dated but not deposited in a public registry. It is in [registration/](registration/README.md) with
  the code as run on 10 June and its results.
- The theorem concerns first-order autoregressions. A small link could still be there: the test would usually miss
  one of 0.01.
- The data are fund prices and index levels from one vendor, not bond spreads or yields.
- The planned score gave no warning before any of the four crises examined. Do not use it as an alarm.

## Reproduce

```bash
pip install -r requirements.txt
python reproduce.py
```

This checks the paper's headline numbers against the results, redraws the figures and tables, and prints PASS or FAIL.
The prices cannot be redistributed; with them, the same command also reruns the market analyses:

```bash
pip install yfinance
python data/fetch_prices.py --out data/prices
python reproduce.py --slow             # also the simulations
python -m pytest                       # tests of the statements and the code
```

To run the sign-flip test on your own data, put it in an array of shape (windows, days, columns), with the columns
grouped by market and scaled to mean zero and unit variance in each window:

```python
from longrun import off_mask, sign_flip_test

mask = off_mask([4, 3, 3, 2])                       # how many columns each market has
excess, flipped, p = sign_flip_test(F, mask, draws=999)
```

## Files

```
theory.py         the statements of the paper as functions
longrun.py        the estimator and the sign-flip test
reproduce.py      reruns the computations and checks the paper's numbers
plots.py          figures and tables
figstyle.py       common figure style
analysis/         one script per analysis
data/             how to fetch the prices
results/          saved output
paper/            the paper and its LaTeX source
registration/     the plan, the code as run on 10 June and its results
lean/             Lean 4 proofs (with Mathlib) of the core statements
tests/            tests of the statements, the code and the saved results
```

This is research on measuring risk. It is not a trading strategy or investment advice.

To cite the paper: Singh, T. (2026). *Zero-Frequency Geometry as a Hidden Dimension of Systemic Risk: A Theorem and a Failed Test*. Preprint, version 2.0.
https://github.com/tanish88f/zero-frequency-geometry

DOIs are reserved for the paper (10.6084/m9.figshare.35468998) and the code (10.6084/m9.figshare.35469001). They are not active yet,
so please cite this repository for now. See also
[CITATION.cff](CITATION.cff).

---

© 2026 Tanish Singh · Iowa State University · Code released under the [MIT License](LICENSE). The paper, results and
figures are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
