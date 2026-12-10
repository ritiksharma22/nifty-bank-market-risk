# Backtest report (Phase 4)

Generated 2026-12-10T12:38:52+00:00. Data status: real NSE data, not simulated. Out-of-sample days 2018-12-19 to 2026-12-09 (1976); each forecast is estimated on the previous 500 returns only. Markov-switching parameters re-estimated every 21 days (filter updated daily). GARCH non-converged days: 0.

## Exceptions and Kupiec POF test

| Method | Conf | Exceptions | Expected | Rate | Kupiec LR | p-value | ES ratio | Mean VaR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical | 95% | 116 | 98.8 | 5.87% | 2.99 | 0.084 | 1.02 | 2.01% |
| Historical | 99% | 37 | 19.8 | 1.87% | 12.09 | 0.001 | 1.03 | 3.83% |
| Gaussian MC | 95% | 82 | 98.8 | 4.15% | 3.18 | 0.074 | 1.36 | 2.24% |
| Gaussian MC | 99% | 37 | 19.8 | 1.87% | 12.09 | 0.001 | 1.44 | 3.19% |
| Student-t MC | 95% | 121 | 98.8 | 6.12% | 4.92 | 0.027 | 1.06 | 1.94% |
| Student-t MC | 99% | 33 | 19.8 | 1.67% | 7.46 | 0.006 | 1.21 | 3.58% |
| GARCH(1,1)-t | 95% | 128 | 98.8 | 6.48% | 8.34 | 0.004 | 1.06 | 1.90% |
| GARCH(1,1)-t | 99% | 31 | 19.8 | 1.57% | 5.51 | 0.019 | 1.06 | 3.16% |
| Markov-switching | 95% | 116 | 98.8 | 5.87% | 2.99 | 0.084 | 1.11 | 2.12% |
| Markov-switching | 99% | 31 | 19.8 | 1.57% | 5.51 | 0.019 | 1.17 | 3.45% |

ES ratio = mean realised loss on exception days / mean forecast ES on those days (1 = ES well calibrated; >1 = ES too low).

## Basel traffic light (99% VaR)

| Method | Exceptions, last 250 days | Zone now | Kupiec p (last 250) | Green windows | Yellow | Red |
|---|---:|---|---:|---:|---:|---:|
| Historical | 9 | yellow | 0.001 | 71.0% | 12.9% | 16.2% |
| Gaussian MC | 8 | yellow | 0.005 | 71.3% | 12.5% | 16.2% |
| Student-t MC | 8 | yellow | 0.005 | 71.3% | 14.0% | 14.7% |
| GARCH(1,1)-t | 3 | green | 0.758 | 78.2% | 13.4% | 8.3% |
| Markov-switching | 6 | yellow | 0.059 | 68.7% | 24.4% | 6.9% |

Window shares are over all overlapping 250-day windows in the test period.

## 99% exceptions by calendar year

| Year | Days | Historical | Gaussian MC | Student-t MC | GARCH(1,1)-t | Markov-switching |
|---|---:|---:|---:|---:|---:|---:|
| 2018 | 8 | 0 | 0 | 0 | 0 | 0 |
| 2019 | 245 | 8 | 8 | 6 | 5 | 1 |
| 2020 | 252 | 16 | 16 | 15 | 10 | 12 |
| 2021 | 248 | 0 | 0 | 0 | 4 | 5 |
| 2022 | 248 | 0 | 1 | 0 | 2 | 2 |
| 2023 | 246 | 0 | 0 | 0 | 3 | 1 |
| 2024 | 248 | 3 | 3 | 3 | 3 | 3 |
| 2025 | 249 | 1 | 1 | 1 | 1 | 1 |
| 2026 | 232 | 9 | 8 | 8 | 3 | 6 |

Expected per full year at 99%: about 2.5.

## Method recommendation

**GARCH(1,1)-t** (fallback: no method passed every rule). Risk-management input, not investment advice.

*No method passed every backtest rule; the choice is the least-bad model and should carry a capital add-on.*

- R1 zone now not red: dropped none.
- R2 Kupiec 99% not rejected: dropped Historical, Gaussian MC, Student-t MC, GARCH(1,1)-t, Markov-switching.
- R3 Kupiec 95% not rejected: dropped none.
- fallback (no method passed R1-R3), R1 survivors ranked by R4/R5 green share, then ES ratio, then mean VaR: candidates GARCH(1,1)-t; chosen GARCH(1,1)-t.

## Limits

- With p = 1% and 1976 days only about 20 exceptions are expected; over 250 days, 2.5. Kupiec has low power: a model can be materially wrong and still pass.
- Kupiec tests the exception count only, not their clustering in time.
- The test period contains one extreme crisis (2020); results depend heavily on it.

## Figures

![fig11_backtest_var99.png](figures/fig11_backtest_var99.png)
![fig12_traffic_light.png](figures/fig12_traffic_light.png)
