"""Phase 2 tests: hand-checked statistics, no-look-ahead of rolling vol, EDA pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from risk1.data_pipeline import main as data_main
from risk1.eda import main as eda_main
from risk1.eda import repo_asof
from risk1.stats_tools import (acf, beta_and_te, describe_returns, drawdown_episodes,
                               ljung_box, rolling_vol)

ROOT = Path(__file__).resolve().parents[1]
REAL_BANK = ROOT / "data" / "raw" / "NIFTY_BANK.xlsx"
REAL_N50 = ROOT / "data" / "raw" / "NIFTY_50.xlsx"
REAL_RBI = ROOT / "data" / "raw" / "RBI_policy_rates.xlsx"


def test_acf_worked_example():
    # x = 1..5, mean 3: rho_1 = [(-2)(-1) + (-1)(0) + (0)(1) + (1)(2)] / 10 = 0.4
    assert np.isclose(acf([1, 2, 3, 4, 5], 1)[1], 0.4)


def test_ljung_box_worked_example():
    # n=5, h=1: Q = 5*7*0.4^2/4 = 1.4 ; p = P[chi2(1) > 1.4]
    lb = ljung_box([1, 2, 3, 4, 5], [1]).iloc[0]
    assert np.isclose(lb["Q"], 1.4) and np.isclose(lb["pvalue"], stats.chi2.sf(1.4, 1))


def test_ljung_box_detects_dependence():
    rng = np.random.default_rng(42)
    e = rng.normal(size=3000)
    ar = np.zeros_like(e)
    for t in range(1, len(e)):
        ar[t] = 0.3 * ar[t - 1] + e[t]
    assert ljung_box(ar, [10])["pvalue"].iloc[0] < 1e-10
    assert ljung_box(e, [10])["pvalue"].iloc[0] > 0.01


def test_jarque_bera_matches_formula():
    rng = np.random.default_rng(42)
    x = rng.standard_t(4, 2000)
    n, d = len(x), x - x.mean()
    s = (d ** 3).mean() / (d ** 2).mean() ** 1.5
    k = (d ** 4).mean() / (d ** 2).mean() ** 2 - 3
    assert np.isclose(describe_returns(x)["jb_stat"], n / 6 * (s ** 2 + k ** 2 / 4))


def test_normal_sample_moments_near_zero():
    rng = np.random.default_rng(42)
    m = describe_returns(rng.normal(0, 0.01, 20000))
    assert abs(m["skew"]) < 0.1 and abs(m["excess_kurtosis"]) < 0.15
    assert np.isclose(m["ann_vol"], 0.01 * np.sqrt(252), rtol=0.03)


def test_rolling_vol_no_lookahead():
    rng = np.random.default_rng(42)
    r = pd.Series(rng.normal(0, 0.01, 200), index=pd.bdate_range("2024-01-01", periods=200))
    v1 = rolling_vol(r, 21).shift(1)                       # forecast form
    r2 = r.copy(); r2.iloc[100] = 0.5                      # shock on day 100
    v2 = rolling_vol(r2, 21).shift(1)
    pd.testing.assert_series_equal(v1.iloc[:101], v2.iloc[:101])   # forecast for day 100 unaffected
    assert v2.iloc[101] > v1.iloc[101]


def test_drawdown_episodes_worked_example():
    p = pd.Series([100, 110, 99, 121, 100, 130], index=pd.bdate_range("2024-01-01", periods=6))
    e = drawdown_episodes(p, top=5)
    assert len(e) == 2
    assert np.isclose(e.loc[0, "depth"], 100 / 121 - 1)          # deepest first
    assert e.loc[0, "peak_date"] == p.index[3] and e.loc[0, "recovery_date"] == p.index[5]
    assert np.isclose(e.loc[1, "depth"], -0.10) and e.loc[1, "days_peak_to_trough"] == 1


def test_unrecovered_episode():
    p = pd.Series([100, 90, 95], index=pd.bdate_range("2024-01-01", periods=3))
    e = drawdown_episodes(p)
    assert pd.isna(e.loc[0, "recovery_date"]) and np.isnan(e.loc[0, "days_trough_to_recovery"])


def test_beta_identity():
    rng = np.random.default_rng(42)
    b = pd.Series(rng.normal(0, 0.01, 500), index=pd.bdate_range("2020-01-01", periods=500))
    p = 1.5 * b
    out = beta_and_te(p, b)
    assert np.isclose(out["beta"], 1.5) and np.isclose(out["correlation"], 1.0)


def test_repo_asof_step_function():
    repo = pd.DataFrame({"effective_date": pd.to_datetime(["2020-01-01", "2020-03-27"]),
                         "repo_rate_pct": [5.15, 4.40]})
    d = pd.DatetimeIndex(pd.to_datetime(["2020-03-26", "2020-03-27", "2020-04-01"]))
    assert repo_asof(d, repo).tolist() == [5.15, 4.40, 4.40]
    with pytest.raises(ValueError):
        repo_asof(pd.DatetimeIndex(pd.to_datetime(["2019-12-31"])), repo)


def test_eda_missing_db_exit_code(tmp_path):
    assert eda_main(["--db", str(tmp_path / "nope.db"), "--out", str(tmp_path)]) == 2


@pytest.mark.skipif(not (REAL_BANK.exists() and REAL_N50.exists()), reason="real files absent")
def test_eda_end_to_end_real(tmp_path):
    db = tmp_path / "r.db"
    assert data_main(["--asset", f"NSEBANK={REAL_BANK}", "--asset", f"NSEI={REAL_N50}",
                      "--rbi-xlsx", str(REAL_RBI), "--repo-csv", str(tmp_path / "repo.csv"),
                      "--db", str(db), "--reports", str(tmp_path)]) == 0
    out = tmp_path / "eda"
    assert eda_main(["--db", str(db), "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text())
    bank = s["assets"]["NSEBANK"]
    assert bank["moments"]["excess_kurtosis"] > 3            # fat tails
    assert bank["ljung_box_squared"][1]["pvalue"] < 1e-6      # volatility clustering
    assert len(s["figures"]) == 6
    assert all((out / "figures" / f).stat().st_size > 10_000 for f in s["figures"])
