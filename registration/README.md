# The plan and the first run

These are the records of the test planned before the data were run, kept as they were written.

- `PLAN.md`: the plan, dated 8 June 2026. It was not deposited in a public registry.
- `registered_test.py`: the code of the run on 10 June 2026. One comment that named a local folder was shortened.
- `registered_results.json`: its output. The decision was RED, which meant stop.

Between those dates the code was corrected to match the plan. The statistic, tests and pass marks did not change.

1. Principal components are fitted inside each window. They had used the full sample.
2. The regression on same-day statistics is fitted on 2013–2014 only and applied to the rest.
3. The ridge penalty is chosen from that regression's residual in the calm period, as planned.
4. Missing values are handled as the plan says, and the run stops if a market loses all its series.
5. More corporate bond funds were listed as fallbacks, because some were not available for the whole period.

The plan calls some mathematical results proved in earlier stages of the project. Use the theorem and proofs in the
paper. To repeat the run, fetch the prices as described in [data/](../data/README.md) and then

```bash
python registration/registered_test.py --help
```
