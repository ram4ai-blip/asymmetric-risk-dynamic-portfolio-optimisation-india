# Asymmetric Risk Modelling and Downside-Risk Portfolio Optimisation in Indian Sectoral Equities

Research code for a paper on five NSE sectoral indices (Nifty Bank, IT, Pharma, FMCG, Auto),
daily data 1 Jan 2016 to 1 Dec 2026.

**Pipeline:** GJR-GARCH(t) marginals -> DCC / ADCC dependence -> rolling monthly backtest of five
portfolios (equal-weight, static minimum-variance, DCC minimum-variance, ADCC minimum-variance,
ADCC-CVaR) -> block-bootstrap tests -> robustness checks.

## Setup
```
pip install -r requirements.txt
```
Put the daily price CSVs in `data/` (columns `Date`, `Price`; dates `dd-mm-YYYY`; file names must
contain `Bank`, `IT`, `Pharma`, `FMCG`, `Auto`). Files with "total" in the name are ignored.
Raw data is not included in this repository.

## Run
```
python qrd_pipeline.py --stage all --rf 0.0734  # everything (about 25-40 min); --rf = annual risk-free rate as a decimal
python qrd_pipeline.py --stage backtest --quick # 3-rebalance sanity check
python qrd_pipeline.py --stage prep|marginals|dcc|backtest|bootstrap|robust
```
Outputs (tables as CSV, figures as PNG) go to `output/`; robustness runs to `output_<name>/`.

## Known limitations (read before citing any result)
- Price indices only: dividends are excluded.
- The risk-free rate is passed with `--rf` (default 0, a placeholder). The working value 0.0734 is a
  10-year G-Sec par yield (RBI/FBIL, week ended 4 Dec 2026) and is a temporary proxy. Sharpe and Sortino
  are not final until a documented short-term (e.g. 91-day T-bill) yield is used.
- IT fails the residual-ARCH diagnostics at lags 10-20 under every specification tried; it is kept as
  GJR(1,1) and reported as a limitation (see the `no_IT` robustness run).
- ADCC follows Cappiello, Engle and Sheppard (2006); verify the reference details before citing.
- Not implemented: Gaussian vs Student-t comparison in the backtest, EGARCH in the backtest,
  99% CVaR optimisation, regime analysis.
