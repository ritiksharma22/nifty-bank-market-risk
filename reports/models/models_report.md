# Models report (Phase 3)

Generated 2026-12-10T12:34:38+00:00. Data status: real NSE data, not simulated. Sample 2016-12-13 to 2026-12-09 (2476 returns). Seed 42, 10,000 Monte Carlo paths.

VaR and ES are positive one-day losses. 'Log' = log loss; 'simple' = fraction of portfolio value. Conditional methods are forecasts for the next trading day after the last date.

## One-day VaR and ES

| Method | Type | Conf | VaR (log) | ES (log) | VaR (simple) | ES (simple) | Check |
|---|---|---:|---:|---:|---:|---:|---|
| Historical | unconditional | 95% | 1.84% | 3.25% | 1.82% | 3.17% | 124 tail obs |
| Gaussian MC | unconditional | 95% | 2.23% | 2.80% | 2.20% | 2.76% | closed form 2.19% / 2.76% |
| Student-t MC | unconditional | 95% | 1.84% | 2.98% | 1.82% | 2.93% | closed form 1.83% / 3.09% |
| Historical | unconditional | 99% | 3.65% | 6.07% | 3.59% | 5.84% | 25 tail obs |
| Gaussian MC | unconditional | 99% | 3.18% | 3.66% | 3.13% | 3.59% | closed form 3.12% / 3.58% |
| Student-t MC | unconditional | 99% | 3.55% | 5.14% | 3.49% | 4.99% | closed form 3.63% / 5.72% |
| GARCH(1,1)-t | conditional | 95% | 1.89% | 2.71% | 1.87% | 2.67% | sigma next 19.8% ann. |
| GARCH(1,1)-t | conditional | 99% | 3.16% | 4.14% | 3.11% | 4.05% | sigma next 19.8% ann. |
| Markov-switching | conditional | 95% | 1.39% | 2.04% | 1.38% | 2.01% | MC 1.36% / 2.01% |
| Markov-switching | conditional | 99% | 2.28% | 3.44% | 2.25% | 3.37% | MC 2.20% / 3.43% |

Monte Carlo noise: across 100 other seeds the Student-t 99% ES (10,000 paths) averages 5.67% with standard deviation 0.38%; the closed form is the more precise figure when the fitted df is low.

At 99%, Gaussian VaR is 0.87x and Gaussian ES 0.60x the historical values.

## GARCH(1,1)-t (returns in percent)

| Parameter | Estimate | Std. error |
|---|---:|---:|
| mu | 0.0732 | 0.0179 |
| omega | 0.0334 | 0.0089 |
| alpha | 0.0988 | 0.0158 |
| beta | 0.8817 | 0.0172 |
| nu | 5.4088 | 0.5686 |

Persistence alpha+beta = 0.9806; half-life 35.3 trading days; unconditional vol 20.8%; next-day conditional vol 19.8% (annualised). Log-likelihood -3651.0; converged: True. In-sample 99% exceedances: 30 of 2476 (expected 24.8).

## Two-state Markov switching

| | Low-vol state | High-vol state |
|---|---:|---:|
| Mean (daily) | 0.0710% | -0.0344% |
| Vol (annualised) | 13.2% | 41.0% |
| Stay probability | 0.9810 | 0.9211 |
| Expected duration (days) | 52.6 | 12.7 |
| Long-run share of time | 80.6% | 19.4% |
| 95% VaR / ES (log) | 1.29% / 1.64% | 4.28% / 5.36% |
| 99% VaR / ES (log) | 1.86% / 2.14% | 6.05% / 6.92% |

Filtered P(high) on the last date 2.4%; next-day P(high) 4.0%. Days classed high-vol by smoothed probability: 18.0%. Share of historical-99%-VaR exceedances falling in the high-vol state: 100%. Regime labels use the full sample and are not available in real time.

## Figures

![fig7_var_es_methods.png](figures/fig7_var_es_methods.png)
![fig8_garch_vol.png](figures/fig8_garch_vol.png)
![fig9_regimes.png](figures/fig9_regimes.png)
![fig10_garch_var_insample.png](figures/fig10_garch_var_insample.png)
