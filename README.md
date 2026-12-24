# Zero-frequency geometry: can markets be linked in a way same-day data cannot see?

Risk measures built on daily correlations look at how markets move on the same day. Markets can also be linked
through moves that build up over the following days. This project proves that same-day covariance says nothing
about such a link, then looks for one between U.S. equities, credit, interest rates and volatility from 2007 to
2024. The test I planned in advance failed. A better test finds no reliable link either.

![Three simulated models of two markets, with long-run correlations 0.9, 0.3 and −0.6, share one same-day law: their clouds of daily returns have the same ellipse, their covariance over longer intervals stretches in different directions, and their running sums differ. A panel on the right shows correlation against the return interval.](figures/idea.png)

**The theorem.** What happens on one day does not say what happens over weeks.

![Four panels. a: the cross-layer shares that noise alone produces, higher for the long run than for the same day. b: the planned rules on 1,000 shuffled copies of the data, few of which pass both. c: long-run minus same-day coupling in 18 yearly windows and their mean, mostly inside the range of sign-flipped copies. d: how often the sign-flip test detects a link of a given size.](figures/summary.png)

**a:** the long-run share is the noisier one, so a gap appears with nothing there. **b:** the planned test allowed 5% false
alarms in calm periods and real data gave 17% (18% with windows every five days, as plotted). Data shuffled so that nothing
is there give 14% at the median, so the test could not work. **c:** the second test compares each year with copies in which
whole days have their sign flipped. The measured coupling is mostly what noise produces. **d:** a true difference of 0.04
would almost always be found, one of 0.01 usually not.

The paper is [paper/main.pdf](paper/main.pdf). It has not been peer reviewed.

## The idea

Two covariance matrices describe the panel. One is the covariance of returns on the same day. The other is the
long-run covariance, which adds up all the delayed effects between days. For each I measure the share that lies
between markets and not within them. If the long-run share is larger than the same-day share, by more than noise
explains, the markets are linked in a way same-day measures miss.

## What is proved

| | Result |
|---|---|
| Theorem 1 | Any two positive definite matrices are the same-day and long-run covariance of some stationary model. One places no restriction on the other. |
| Corollary 1 | With four markets and no same-day link at all, the long-run share between markets can be anything from 0 up to 75%. |
| Proposition 1 | Flipping the sign of whole days leaves every same-day statistic unchanged and gives a valid test under a stated symmetry. |

## What the data show

| | Real data | When nothing is there |
|---|---|---|
| Planned test: false alarms in calm periods (limit 5%) | 17%, failed | 14% at the median, fails two times in three |
| Planned test: early signal before four crises | none | |
| Sign-flip test: long-run minus same-day share | 0.037 | 0.028 on average, p = 0.19 |

- The sign-flip test rejects 5% of the time when there is no link. With a link planted in the real returns it finds
  a difference of 0.042 in 96% of samples and 0.007 in 20%.
- Of the six pairs of markets, only credit and rates stand out (adjusted p = 0.03). Bond funds with slow prices can
  produce that on their own.

## Limits

- The sign-flip test was chosen after the planned test failed, on the same data. It is not a registered result.
- The plan was dated but not deposited in a public registry. It is in [registration/](registration/README.md) with
  the original code and results.
- A small link could still be there. The test would usually miss one of 0.01.
- The data are fund prices and index levels from one vendor, not bond spreads or yields.
- The planned score gave no warning before any crisis. Do not use it as an alarm.

## Run it

```bash
pip install -r requirements.txt
python -m pytest                       # a few seconds
python plots.py                        # the figures and the paper's tables
python analysis/simulation.py          # size, power and the noise floor
```

The market results need daily prices, which I cannot redistribute.

```bash
pip install yfinance
python data/fetch_prices.py --out data/prices
python analysis/registered_checks.py   # the planned rules on real and shuffled data
python analysis/coupling_test.py       # the sign-flip test, pairs and next-day correlations
python analysis/planted_link.py        # power on real returns
```

To run the test on your own data, put it in an array of shape (windows, days, columns), with the columns grouped by
market and scaled to mean zero and unit variance in each window:

```python
from longrun import off_mask, sign_flip_test

mask = off_mask([4, 3, 3, 2])                       # how many columns each market has
excess, flipped, p = sign_flip_test(F, mask, draws=999)
```

## Where the numbers come from

| Result | Script | Saved output |
|---|---|---|
| Planned test, original run | `registration/registered_test.py` | `registration/registered_results.json`, `results/registered_series.csv` |
| Planned rules on shuffled data | `analysis/registered_checks.py` | `results/registered_checks.json`, `results/shuffled_draws.csv` |
| Sign-flip test | `analysis/coupling_test.py` | `results/coupling_test.json`, `results/windows.csv` |
| Pairs of markets, next-day correlations | `analysis/coupling_test.py` | `results/pairs.csv`, `results/lead_lag.csv` |
| Size, power, noise floor | `analysis/simulation.py`, `analysis/planted_link.py` | `results/simulation.json`, `results/planted_link.json` |

## What's here

```
longrun.py        the estimator, the sign-flip test and the construction in Theorem 1
analysis/         one script per analysis
data/             how to fetch the prices
results/          saved output
paper/            the paper and its LaTeX source
registration/     the original plan, code and results
tests/            checks of the code, the theorem and the saved results
```

This is research on measuring risk. It is not a trading strategy or investment advice.

To cite the paper: Singh, T. (2026). *Zero-Frequency Geometry as a Hidden Dimension of Systemic Risk: A Theorem and a Failed Test*. Preprint.
https://github.com/tanish88f/zero-frequency-geometry

DOIs are reserved for the paper (10.6084/m9.figshare.35468998) and the code (10.6084/m9.figshare.35469001). They are not active yet,
so please cite this repository for now. See also
[CITATION.cff](CITATION.cff).

---

© 2026 Tanish Singh · Iowa State University · Code released under the [MIT License](LICENSE). The paper, results and
figures are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
