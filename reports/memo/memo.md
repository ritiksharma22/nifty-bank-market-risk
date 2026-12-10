# Risk memo: NIFTY Bank portfolio, one-day market risk

To: Risk committee. Data through 2026-12-09. **Risk-management input, not investment advice.**

## Recommendation

Use GARCH(1,1)-t 99% one-day VaR, scaled by a calibration multiplier k = 1.15, as the daily limit metric, with a limit of 5.75% of portfolio value and an early warning at 80%. Today the calibrated VaR is 3.18%, a utilisation of 55% (status OK). No model passed every backtest test, so this is the least-bad model plus an add-on, not a clean pass.

## Data and return shape

NIFTY Bank index (portfolio proxy) and NIFTY 50 (benchmark), 2,476 daily log returns from 2016-12-13 to 2026-12-09 (NSE exports); RBI repo-rate table. Real data, not simulated.

Annualised volatility 21.6%; skew -1.20; excess kurtosis 20.6 (fitted Student-t df 2.9); maximum drawdown -47.9% (2020-03-23). Squared returns are strongly autocorrelated (Ljung-Box Q(10) = 1,063), so volatility clusters. Beta to NIFTY 50 is 1.18 (correlation 0.89).

## VaR, ES and backtest (99%, one day)

| Method | VaR | ES | Exceptions | Kupiec p | Zone now (last 250) | Green windows | ES ratio |
|---|---:|---:|---:|---:|---|---:|---:|
| Historical | 3.59% | 5.84% | 37 | 0.001 | yellow (9) | 71% | 1.03 |
| Gaussian MC | 3.13% | 3.59% | 37 | 0.001 | yellow (8) | 71% | 1.44 |
| Student-t MC | 3.49% | 4.99% | 33 | 0.006 | yellow (8) | 71% | 1.21 |
| GARCH(1,1)-t | 3.11% | 4.05% | 31 | 0.019 | green (3) | 78% | 1.06 |
| Markov-switching | 2.25% | 3.37% | 31 | 0.019 | yellow (6) | 69% | 1.17 |

VaR and ES as % of portfolio value for the next trading day (GARCH and regime: conditional). Exceptions over 1,976 out-of-sample days; expected 19.8.

A Gaussian model understates the tail: at 99% its VaR is 0.87x and its ES 0.60x the historical values.

Each method was re-estimated daily on the previous 500 returns and tested on 1,976 days (2018-12-19 to 2026-12-09); 19.8 exceptions are expected at 99%. Every method has too many exceptions over the full period (Kupiec rejects at 5%). GARCH(1,1)-t has the fewest, is the only one in the Basel green zone today (3 exceptions in 250 days) and has the best ES calibration (ES ratio 1.06).

## Volatility and regimes

GARCH(1,1)-t persistence is 0.981 (half-life 35 trading days); next-day conditional volatility 19.8% annualised. A two-state regime model finds a calm state (13.2% vol, mean stay 53 days) and a stressed state (41.0%, 13 days); next-day probability of the stressed state 4.0%.

## Limit

k = 1.15 is the smallest multiplier that cuts backtest exceptions from 31 to the expected 19. The limit is the 90th percentile of calibrated daily VaR over the backtest, rounded up to 0.25%; it would have been exceeded on 8.8% of days, i.e. only in stress. ES at the limit is 7.16% of value. Escalate on WARNING; on BREACH reduce exposure or obtain approval; re-calibrate k if the Basel zone turns yellow or red.

## Limitations

- Backtests have low power: about 2.5 exceptions are expected per year, so a wrong model can pass and a sound one can fail.
- Kupiec tests the count of exceptions only, not their clustering; the exceptions here cluster in 2019-2020 and 2026.
- k is fitted on the same backtest it corrects (in-sample for that period).
- Regime labels are full-sample (smoothed) and not available in real time; the regime model assumes normal returns within each state.
- Ten years contain one extreme crisis (March 2020); tail estimates rest on few observations.
- An index is a proxy: a real bank-stock portfolio adds stock-specific and liquidity risk.
