<div align="center">

# NIFTY Bank Market Risk

**A reproducible market-risk study of an Indian bank-stock portfolio:<br>
one-day VaR and Expected Shortfall, five models, an out-of-sample backtest, and a daily risk limit.**

Python · pandas · NumPy · SciPy · Matplotlib · Streamlit · SQLite · LaTeX

**[Open the live dashboard](https://nifty-bank-market-risk-he7fscjc74w7lutej5tsr9.streamlit.app/)**<br>
<sub>Access is by invitation while the repository is private.</sub>

*Results are a risk-management input, **not investment advice**.*

[Problem statement](#problem-statement) ·
[Overview](#overview) ·
[Results](#results) ·
[Features](#features-and-status) ·
[How it works](#how-it-works) ·
[Quick start](#quick-start) ·
[Usage](#usage) ·
[Dashboard](#dashboard) ·
[Structure](#project-structure) ·
[Testing](#testing) ·
[Limitations](#limitations) ·
[Roadmap](#roadmap) ·
[Data and terms](#data-sources-and-terms) ·
[Author](#author)

</div>

---

---

## Overview

How much could a portfolio of Indian bank stocks lose in a single day, which model measures that best,
and what daily limit should follow from it?

This project answers those questions end to end with real data. It uses the **NIFTY Bank** index as the
portfolio proxy and **NIFTY 50** as the benchmark, about ten years of daily closes exported from NSE, plus
the RBI policy-rate table. It covers:

- **Data:** cleaning, calendar checks and quality flags.
- **Analysis:** the shape of returns, then five ways of estimating one-day **Value-at-Risk (VaR)** and
  **Expected Shortfall (ES)**.
- **Validation:** a rolling out-of-sample backtest of each method.
- **Decision:** a rule-based choice of method, turned into a calibrated daily risk limit.
- **Communication:** an Excel exhibit, a two-page committee memo, a teaching handbook and an interactive
  dashboard.

One command, `make run`, rebuilds everything from the raw files.

## Problem statement

### In one sentence
If you hold ₹1 crore of Indian bank shares, **how much could you lose in a single bad day, how sure can you be
of that number, and how large a daily loss should you allow before acting?**

### The situation
The **NIFTY Bank** index tracks the share prices of India's largest listed banks. Anyone who holds those bank
shares, such as a fund, a treasury desk or an individual investor, gains or loses money every trading day as
prices move. Most days the move is small. Occasionally it is huge: on 23 March 2020, during the COVID crash,
the index fell about 18% in one day. Over January–March 2020 it lost 47.9% from its peak.

A risk manager cannot predict *which way* prices will move tomorrow; nobody can do that reliably. What they
*can* do is estimate **how big a loss is plausible**, and set rules so the organisation is never surprised by
a loss it cannot afford.

### The questions this project answers

| Question | The tool used | Plain meaning |
|---|---|---|
| How bad is a "bad day"? | **Value-at-Risk (VaR)** | A loss level that should be beaten on only about 1 day in 100 (at 99%) |
| When a bad day does happen, how bad on average? | **Expected Shortfall (ES)** | The average loss on those worst days |
| Is risk the same every day? | **GARCH** and **regime** models | No: calm and turbulent periods come in waves |
| Which way of measuring risk can we trust? | **Backtesting** | Replay eight years day by day and count how often each model's forecast was beaten |
| What limit should we set? | **Calibrated risk limit** | A daily loss budget, with a warning before it is reached |

### Why it is harder than it looks
1. **The usual textbook model fails.** Many calculators assume returns follow a smooth "bell curve" (normal
   distribution). Bank stocks don't: days beyond 4 standard deviations happened **19 times** in ten years,
   where a bell curve expects about **0.16**. A bell-curve model therefore understates the worst losses; here
   its 99% Expected Shortfall is only **0.60×** what history shows.
2. **Risk changes over time.** A big move today makes another big move tomorrow more likely, so a single
   long-run number can be dangerously stale in a crisis.
3. **A model can look good on paper and fail in practice.** The only honest test is to make forecasts using
   only the information available at the time, then compare them with what actually happened.

### What the project delivers
Starting from public data files (NSE index history and the RBI policy-rate table), one command:
- cleans and checks the data;
- measures risk five different ways;
- **backtests** each way over 1,976 trading days;
- picks the most reliable one using written rules;
- turns it into a **daily limit**, with an Excel sheet, a two-page committee memo, a teaching handbook and an
  interactive dashboard.

For example, with ₹1 crore invested and data up to 9 December 2026, the recommended model put a one-in-100
bad day at about **₹3.2 lakh** (3.18% of value), against a limit of **₹5.75 lakh** (5.75%). About 55% of the
limit was in use.

### Who it is for
- **Risk committees and analysts** who need a transparent, auditable risk number and limit.
- **Learners** who want to see VaR, ES, GARCH, regime models and backtesting built from scratch on real
  Indian market data. The handbook explains every equation.

### What it is not
- **Not a trading signal or a price forecast.** It estimates the size of possible losses, not their direction.
- **Not investment advice.** It is an input to risk management.
- **Not a model of any specific fund.** The index stands in for a bank-stock portfolio.
## Results

Data through 2026-12-09; real NSE data, not simulated. Risk-management input, not investment advice.

| Method | 99% VaR | 99% ES | Exceptions | Kupiec p | Zone now | Green windows |
|---|---:|---:|---:|---:|---|---:|
| Historical | 3.59% | 5.84% | 37 | 0.001 | yellow (9) | 71% |
| Gaussian MC | 3.13% | 3.59% | 37 | 0.001 | yellow (8) | 71% |
| Student-t MC | 3.49% | 4.99% | 33 | 0.006 | yellow (8) | 71% |
| GARCH(1,1)-t | 3.11% | 4.05% | 31 | 0.019 | green (3) | 78% |
| Markov-switching | 2.25% | 3.37% | 31 | 0.019 | yellow (6) | 69% |

Expected exceptions: 19.8 over 1,976 out-of-sample days.

**Recommendation.** Use GARCH(1,1)-t 99% one-day VaR, scaled by a calibration multiplier k = 1.15, as the daily limit metric, with a limit of 5.75% of portfolio value and an early warning at 80%. Today the calibrated VaR is 3.18%, a utilisation of 55% (status OK). No model passed every backtest test, so this is the least-bad model plus an add-on, not a clean pass.

Full write-up: `reports/memo/memo.pdf`; exhibit: `reports/Project1_Risk_Exhibit.xlsx`.
<!-- RESULTS:END -->

> The block above is regenerated by `make memo` between the `RESULTS` markers. Keep the markers if you edit
> this file. VaR and ES are next-day losses as a percentage of portfolio value. "Exceptions" are days on which
> the realised loss beat the forecast made the day before.

<table>
<tr>
<td width="50%"><img src="reports/models/figures/fig7_var_es_methods.png" alt="One-day VaR and ES by method at 95% and 99% confidence"></td>
<td width="50%"><img src="reports/backtest/figures/fig12_traffic_light.png" alt="Basel traffic light: 99% VaR exceptions in the trailing 250 days for each method"></td>
</tr>
<tr>
<td><sub>Next-day VaR and ES by method (log loss)</sub></td>
<td><sub>99% exceptions in the trailing 250 days, against the Basel zones</sub></td>
</tr>
</table>

**Other findings** (from `reports/eda` and `reports/models`):

| Finding | Value |
|---|---|
| Annualised volatility, NIFTY Bank / NIFTY 50 | 21.6% / 16.3% |
| Skew / excess kurtosis (NIFTY Bank) | −1.20 / 20.55, so the tails are fat (a normal curve has 0) |
| Fitted Student-t degrees of freedom | 2.91 |
| Ljung-Box Q(10) on squared returns | 1,062.8: volatility clusters strongly |
| GARCH(1,1)-t persistence / half-life | 0.9806 / 35.3 trading days |
| Two-state regimes: calm / stressed volatility | 13.2% / 41.0% annualised; stressed about 19.4% of the time in the long run |
| Maximum drawdown (NIFTY Bank) | −47.9%, trough on 2020-03-23 |
| Beta to NIFTY 50 / correlation | 1.18 / 0.89 |

---

## Features and status

| Area | What exists | Status |
|---|---|---|
| Data layer | Reads NSE CSV/XLSX exports and the RBI policy-rate table; builds the schema, gap report and quality flags | ✅ Built and tested |
| Exploratory analysis | Moments, Jarque-Bera, QQ plot, ACF, Ljung-Box, rolling 21/63-day volatility, drawdown episodes, repo-rate overlay | ✅ Built and tested |
| Risk models | Historical, Gaussian MC and Student-t MC VaR/ES (with closed-form checks), GARCH(1,1)-t, two-state Markov switching | ✅ Built and tested |
| Backtest | Rolling 500-day out-of-sample test, Kupiec POF, Basel traffic light, rule-based method recommendation | ✅ Built and tested |
| Risk limit | Calibration multiplier, percentile-based limit, utilisation and status | ✅ Built and tested |
| Excel exhibit | One sheet with 46 live formulas and a portfolio-value input cell | ✅ Formulas recalculate with 0 errors in LibreOffice |
| Memo and handbook | Two-page memo and a 12-page teaching handbook, generated from LaTeX templates | ✅ Built |
| Dashboard | Nine-tab Streamlit app with explanations and what-if tools | ⚠️ Every code path is tested with a stand-in for Streamlit; rendering in a live session still needs confirming |
| Continuous integration | GitHub Actions runs `pytest` on every push and pull request | ✅ Workflow file present |

---

## How it works

Each stage reads only what earlier stages wrote. `make run` executes them in order.

```mermaid
flowchart TD
    A["Raw files in data/raw: NIFTY Bank, NIFTY 50, RBI rates"] --> B["data_pipeline: clean, check calendar, flag, compute returns"]
    B --> C["SQLite database: data/risk.db"]
    C --> D["eda: return shape, autocorrelation, drawdowns"]
    C --> E["models: five VaR and ES methods, GARCH, regimes"]
    C --> F["backtest: rolling 500 days, Kupiec, traffic light, recommendation"]
    F --> G["limits: multiplier k, limit, utilisation"]
    E --> G
    D --> H["Outputs: Excel exhibit, memo PDF, handbook PDF"]
    E --> H
    G --> H
    E --> I["Streamlit dashboard, reads the reports folder"]
    F --> I
    G --> I
```

<sub>If the diagram does not display: raw files → data_pipeline → database → eda, models, backtest → limits →
exhibit, memo, handbook and dashboard.</sub>

**What happens during `make run`:**

1. **Ingest and clean** (`data_pipeline.py`). Price files are parsed into a canonical schema and written to
   SQLite (DuckDB is used instead if installed). Missing weekdays are classified, never silently
   forward-filled. Gaps of 3 business days or fewer are filled only when a holiday calendar shows they were
   trading days, and filled rows are excluded from returns. Moves beyond 10σ and possible stock splits are
   flagged, never deleted.
2. **Explore** (`eda.py`). Return moments, normality and autocorrelation tests, rolling volatility and
   drawdowns go to `reports/eda/`.
3. **Model** (`models.py`). Five VaR/ES methods (seed 42, 10,000 Monte Carlo paths, 95% and 99%), a
   GARCH(1,1) with Student-t shocks, and a two-state Markov-switching model.
4. **Backtest** (`backtest.py`). For every day after the first 500, each method is re-estimated on the
   previous 500 returns only, so there is no look-ahead, and forecasts that day's VaR/ES. Kupiec and Basel
   traffic-light statistics follow, then a written rule set picks a method.
5. **Limit** (`limits.py`). The smallest multiplier k that brings past exceptions down to the expected count
   is applied to the chosen method's 99% VaR. The limit is the 90th percentile of the calibrated VaR,
   rounded up to 0.25%.
6. **Publish** (`exhibit.py`, `memo.py`, `handbook.py`). The Excel exhibit, the memo with this README's
   results block, and the handbook are generated from the summary files.

### What was built and how

- **Hand-written estimators.** `arch` and `statsmodels` were not available in the build environment, so
  GARCH(1,1)-t (maximum likelihood with SciPy's SLSQP, Hessian standard errors) and the Markov-switching
  model (EM with Hamilton filter and Kim smoother) are written in `garch.py` and `regimes.py`. Both are
  tested by recovering known parameters from simulated data.
- **Closed forms beside Monte Carlo.** Gaussian and Student-t VaR/ES have exact formulas in `var_es.py`,
  reported next to the simulated values. The regime-mixture VaR is solved exactly, and its ES uses the normal
  partial expectation.
- **Statistics with formulas in the docstrings.** ACF, Ljung-Box, Jarque-Bera, drawdowns, beta and
  tracking error are written explicitly in `stats_tools.py`.
- **Templated documents.** The memo and handbook are filled from summary files. The handbook build fails if
  any placeholder is missing or unused.
- **Conventions** (`config.py`): log returns; VaR and ES as positive losses; seed 42; 10,000 paths;
  95% and 99%; two regimes; √252 annualisation.

---

## Quick start

**Requirements:** Python 3.13 (the version the code was tested on; `pyproject.toml` declares ≥ 3.11), `make`,
and a LaTeX installation with `pdflatex` for the memo and handbook. LibreOffice (`soffice`) is optional and
only used to check the Excel formulas; pandoc is an optional fallback for the handbook.

```bash
git clone https://github.com/<your-username>/<repository>.git
cd <repository>

python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Add the raw data.** Raw data are not part of the repository. Create `data/raw/` and place three files
there with exactly these names:

| File | Content |
|---|---|
| `data/raw/NIFTY_BANK.xlsx` | NSE "Historical Data" export for NIFTY BANK (CSV is also accepted) |
| `data/raw/NIFTY_50.xlsx` | NSE export for NIFTY 50 (the benchmark) |
| `data/raw/RBI_policy_rates.xlsx` | RBI "Major Monetary Policy Rates" table |

An optional `data/raw/nse_holidays.csv` (one column, `date`, in YYYY-MM-DD format) enables gap filling.

```bash
make run     # full pipeline, about 6 minutes on the build machine (the backtest takes most of it)
make test    # test suite
```

---

## Usage

| Command | What it produces |
|---|---|
| `make data` | `data/risk.db`, `reports/data_quality_report.md`, `reports/gap_report.csv` |
| `make eda` | `reports/eda/`: summary, tables, 6 figures, `eda_report.md` |
| `make models` | `reports/models/`: VaR/ES for 5 methods, GARCH-t, regimes, 4 figures |
| `make backtest` | `reports/backtest/`: daily forecasts, Kupiec, traffic light, recommendation, 2 figures |
| `make backtest-eval` | Recomputes the backtest statistics and recommendation from saved forecasts, in seconds |
| `make limits` | `reports/limits/summary.json`: k, limit, utilisation, status |
| `make exhibit` | `reports/Project1_Risk_Exhibit.xlsx`; type the portfolio value into the yellow cell B6 |
| `make memo` | `reports/memo/memo.{md,tex,pdf}`, and refreshes the results block of this README |
| `make report` | `reports/project_handbook.{tex,pdf}` |
| `make run` | All of the above, in order |
| `make dashboard` | Starts the Streamlit app |
| `make clean` | Removes the database and generated reports |

Each stage exits with a non-zero code and a clear message when an input is missing or fails validation.

---

## Dashboard
**Live app:** [nifty-bank-market-risk on Streamlit](https://nifty-bank-market-risk-he7fscjc74w7lutej5tsr9.streamlit.app/) (access by invitation while the repository is private).

```bash
make dashboard        # same as: streamlit run app/streamlit_app.py
```

The app reads only `reports/`, so it needs `make run` (or committed report files) first.

- **Sidebar:** portfolio value in INR, confidence level, the model to inspect, a chart period, and a switch
  that shows or hides the explanations.
- **Tabs:** Overview · Returns & tails · VaR & ES · Volatility (GARCH) · Regimes · Backtest · Risk limit ·
  Data & methods · Glossary.
- **What-if tools:** a volatility-shock decay path, the probability of a stressed day, a Kupiec calculator
  and the limit settings. They recompute with the project's tested functions and leave the official results
  unchanged.
- **Interaction:** charts show values on hover and can be zoomed and panned; tables can be downloaded as CSV.

The calculations behind the app live in `src/risk1/dashboard_data.py` and the charts in
`src/risk1/dashboard_charts.py`.

> **On Streamlit Community Cloud** the app needs the CSV files under `reports/` to be in the repository.
> If they are excluded by `.gitignore`, it stops with a "Missing outputs" message. Those CSVs contain daily
> index returns; see [Data sources and terms](#data-sources-and-terms) before publishing them.

---

## Project structure

```text
.
├── Makefile                  one command per pipeline stage; `make run` builds everything
├── requirements.txt          pinned Python dependencies (Streamlit not yet pinned)
├── pyproject.toml            package metadata and pytest configuration
├── sql/schema.sql            portable SQLite/DuckDB schema
├── src/risk1/
│   ├── config.py             project-wide conventions (seed, paths, confidence levels)
│   ├── ingest.py             NSE and RBI readers
│   ├── trading_calendar.py   missing-day classification and gap filling
│   ├── quality.py            log returns and quality flags
│   ├── db.py                 database access (DuckDB or SQLite)
│   ├── data_pipeline.py      stage 1 entry point
│   ├── stats_tools.py        ACF, Ljung-Box, moments, drawdowns, robust t-fit
│   ├── eda.py                stage 2 entry point and figures
│   ├── var_es.py             historical, Gaussian and Student-t VaR/ES
│   ├── garch.py              GARCH(1,1)-t estimation and forecasts
│   ├── regimes.py            two-state Markov switching (EM)
│   ├── models.py             stage 3 entry point and figures
│   ├── backtest.py           rolling backtest, Kupiec, traffic light, recommendation
│   ├── backtest_report.py    backtest report and figures
│   ├── limits.py             calibration multiplier and limit
│   ├── exhibit.py            Excel exhibit
│   ├── memo.py               memo and README results block
│   ├── handbook.py           teaching handbook
│   ├── dashboard_data.py     dashboard calculations
│   └── dashboard_charts.py   dashboard charts
├── app/streamlit_app.py      dashboard
├── templates/handbook.tex.tmpl
├── tools/recalc_check.py     LibreOffice formula-error check for the exhibit
├── tests/                    pytest suite (94 tests)
├── reports/                  generated outputs: figures, summaries, memo, handbook, exhibit
├── .github/workflows/tests.yml
└── data/raw/                 your raw files (not committed)
```

---

## Testing

```bash
make test
```

The suite has 94 tests. They include worked examples checked by hand: Kupiec at N = 250 with 0, 5 and 10
exceptions; ACF and Ljung-Box on 1…5; Gaussian and Student-t closed forms. They also cover:

- recovery of GARCH and regime parameters from simulated data;
- no-look-ahead checks on volatility forecasts and backtest forecasts;
- the exhibit's live formulas and the generation of the memo and handbook;
- a run of the whole dashboard script through a stand-in for Streamlit, across eight scenarios.

Tests that need the raw data or the database skip automatically, which is what happens in GitHub Actions.

**Contributing:** there are no contribution guidelines yet. Before opening a pull request, run `make test`.
New numbers in documents should come from pipeline outputs, not be typed in.

---

## Limitations

**Confirmed by the project's own results:**

- **No method passes the full-period 99% Kupiec test.** GARCH(1,1)-t is recommended as the least-bad
  method, with an add-on.
- **The calibration multiplier k is in-sample:** it is fitted on the same backtest it corrects.
- **Backtests have low power:** about 2.5 exceptions are expected per year at 99%. Kupiec counts exceptions
  but ignores their clustering.
- **The test period has one extreme crisis** (March 2020), which dominates tail estimates.
- **Regime labels can use hindsight.** Smoothed probabilities use the full sample; only filtered
  probabilities are real-time.
- **Normality is assumed in places** the data reject: the Gaussian model, and each state of the regime model.
- **The index is a proxy.** A real bank-stock portfolio adds stock-specific and liquidity risk.

**Needs verification:**

- GARCH and Markov-switching results have not been cross-checked against `arch` and `statsmodels`.
- The dashboard has not yet been confirmed end to end in a live Streamlit session; Streamlit's version is
  not pinned.
- Only Python 3.13 has been tested.
- Without a holiday calendar, missing weekdays are treated as exchange holidays; this has not been checked
  against NSE's official holiday list.

---

## Roadmap

In rough order of usefulness and effort:

1. **Pin Streamlit** in `requirements.txt` after confirming the dashboard works.
2. **Cross-check GARCH and regimes** against `arch` and `statsmodels` in a test.
3. **Add a holiday calendar** (`data/raw/nse_holidays.csv`) so real data gaps can be told apart from
   holidays.
4. **Strengthen the backtest** with Christoffersen's independence test and an ES backtest
   (Acerbi–Székely).
5. **Add a summary-only dashboard mode** for public deployment without daily data.
6. **Model a real portfolio** with constituent bank stocks and weights, instead of the index proxy.

---

## Data sources and terms

Raw data are downloaded by each user and are not redistributed by this repository (`data/` is in
`.gitignore`). What follows is a summary of the sources' public pages, not legal advice; details and links
are in section 9 of `reports/project_handbook.pdf`.

- **NSE / NSE Indices:** NIFTY Bank and NIFTY 50 history. NSE Indices states that using or distributing its
  index data, or building financial products on it, requires a licence. The terms of the specific download
  used here were **not confirmed**.
- **Reserve Bank of India:** policy-rate table, acknowledged as "Source: Reserve Bank of India". Reuse terms
  for this table were **not confirmed**.
- **Yahoo Finance via yfinance:** mentioned as an optional source but not used for these results.

---

## License and acknowledgments

**License:** none yet. No license file is included, so default copyright applies. If you want others to
reuse the code, add one; any licence covers the code only, not NSE or RBI data.

**Data:** NSE / NSE Indices (index history) and the Reserve Bank of India (policy rates).

---

<div align="center"><sub>Every number in this README comes from <code>make run</code> outputs.
Risk-management input, not investment advice.</sub></div>
