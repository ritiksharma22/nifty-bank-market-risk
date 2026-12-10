# EDA report (Phase 2)

Generated 2026-12-10T12:34:34+00:00 from `data/risk.db`. Data status: real NSE/RBI data, not simulated.

## Return moments

| Series | Sample | n | Ann. vol | Skew | Excess kurtosis | Min | Max | JB p-value |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| NIFTY Bank | all | 2476 | 21.62% | -1.20 | 20.55 | -18.31% | 10.00% | < 1e-300 |
| NIFTY Bank | ex 10σ | 2475 | 20.81% | -0.25 | 8.84 | -9.98% | 10.00% | < 1e-300 |
| NIFTY 50 | all | 2476 | 16.30% | -1.39 | 22.30 | -13.90% | 8.40% | < 1e-300 |
| NIFTY 50 | ex 10σ | 2475 | 15.68% | -0.44 | 10.43 | -8.67% | 8.40% | < 1e-300 |

Fitted Student-t degrees of freedom: NIFTY Bank 2.91, NIFTY 50 3.56.

## Serial dependence (Ljung-Box)

| Series | Tested | Lag | Q | p-value |
|---|---|---:|---:|---:|
| NIFTY Bank | r | 5 | 19.7 | 1.4e-03 |
| NIFTY Bank | r | 10 | 37.1 | 5.5e-05 |
| NIFTY Bank | r | 20 | 62.8 | 2.6e-06 |
| NIFTY Bank | r² | 5 | 495.1 | 9.3e-105 |
| NIFTY Bank | r² | 10 | 1062.8 | 5.5e-222 |
| NIFTY Bank | r² | 20 | 1302.1 | 1.1e-263 |
| NIFTY 50 | r | 5 | 27.5 | 4.7e-05 |
| NIFTY 50 | r | 10 | 70.9 | 3.0e-11 |
| NIFTY 50 | r | 20 | 106.7 | 7.7e-14 |
| NIFTY 50 | r² | 5 | 777.1 | 1.0e-165 |
| NIFTY 50 | r² | 10 | 1598.0 | < 1e-300 |
| NIFTY 50 | r² | 20 | 1811.4 | < 1e-300 |

## Volatility and drawdowns

| Series | 21d vol median | 21d vol max (date) | 63d vol last | Max drawdown (date) | Current drawdown |
|---|---:|---:|---:|---:|---:|
| NIFTY Bank | 15.3% | 106.6% (2020-04-09) | 18.5% | -47.9% (2020-03-23) | -0.8% |
| NIFTY 50 | 11.7% | 89.5% (2020-04-09) | 15.5% | -38.4% (2020-03-23) | -1.4% |

Top drawdown episodes, NIFTY Bank:

| Peak | Trough | Recovery | Depth | Days to trough | Days to recover |
|---|---|---|---:|---:|---:|
| 2020-01-02 | 2020-03-23 | 2021-01-13 | -47.9% | 56 | 203 |
| 2021-10-26 | 2022-06-16 | 2022-09-14 | -20.9% | 159 | 61 |
| 2026-02-18 | 2026-03-30 | 2026-11-16 | -18.3% | 26 | 156 |
| 2021-02-15 | 2021-04-12 | 2021-09-16 | -17.5% | 37 | 107 |
| 2019-06-03 | 2019-09-19 | 2019-11-26 | -15.5% | 73 | 44 |

Top drawdown episodes, NIFTY 50:

| Peak | Trough | Recovery | Depth | Days to trough | Days to recover |
|---|---|---|---:|---:|---:|
| 2020-01-14 | 2020-03-23 | 2020-11-09 | -38.4% | 48 | 158 |
| 2021-10-18 | 2022-06-17 | 2022-11-24 | -17.2% | 166 | 108 |
| 2024-09-26 | 2025-03-04 | 2026-01-02 | -15.8% | 109 | 206 |
| 2026-01-02 | 2026-10-08 | not recovered | -15.6% | 188 | - |
| 2018-08-28 | 2018-10-26 | 2019-04-16 | -14.6% | 39 | 117 |

## Portfolio vs benchmark

Common days 2476; beta 1.182; correlation 0.891; annualised tracking error 10.26%.

## Repo rate

In effect at start 6.25%, at end 6.00% (range 4.00-6.50%); 22 changes in the window (10 hikes, 12 cuts). The overlay is descriptive; no causal claim is made.

## Figures

![fig1_level_drawdown.png](figures/fig1_level_drawdown.png)
![fig2_returns.png](figures/fig2_returns.png)
![fig3_rolling_vol.png](figures/fig3_rolling_vol.png)
![fig4_distribution_qq.png](figures/fig4_distribution_qq.png)
![fig5_acf.png](figures/fig5_acf.png)
![fig6_repo_overlay.png](figures/fig6_repo_overlay.png)
