# Prices

Yahoo's terms do not allow redistribution, so the prices are not here. Fetch them with

```bash
pip install yfinance
python data/fetch_prices.py --out data/prices
```

The script requests 13 equity funds, 11 corporate bond funds, Treasury funds and volatility indices, and keeps each
series that covers at least 95% of the period. My download on 10 June 2026 kept 25. They are listed in Appendix B of
the paper.

Adjusted prices change when dividends are paid, so later downloads can differ slightly from the ones used in the paper.
