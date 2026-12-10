"""Phase 1 tests: ingest, calendar/gaps, returns, quality flags, DB round-trip, CLI exit codes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risk1 import DataError
from risk1 import db as dbm
from risk1.data_pipeline import main
from risk1.ingest import parse_rbi_policy_rates, read_nse_index_file, read_repo_csv, write_repo_csv
from risk1.quality import compute_log_returns, price_flags, return_flags
from risk1.trading_calendar import apply_gap_fills, build_gap_report
from tests.conftest import make_nse_frame

ROOT = Path(__file__).resolve().parents[1]
REAL_BANK = ROOT / "data" / "raw" / "NIFTY_BANK.xlsx"
REAL_RBI = ROOT / "data" / "raw" / "RBI_policy_rates.xlsx"


# ---------- ingest ----------
def test_read_nse_csv_canonical(nse_csv):
    df = read_nse_index_file(nse_csv)
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume", "turnover_cr"]
    assert df["date"].is_monotonic_increasing and len(df) == 13


def test_conflicting_duplicate_raises(tmp_path):
    f = make_nse_frame(["2024-01-01", "2024-01-01"], [100, 101])
    p = tmp_path / "d.csv"
    f.to_csv(p, index=False)
    with pytest.raises(DataError, match="conflicting"):
        read_nse_index_file(p)


def test_exact_duplicate_collapsed_and_counted(tmp_path):
    f = make_nse_frame(["2024-01-01", "2024-01-01", "2024-01-02"], [100, 100, 101])
    p = tmp_path / "d.csv"
    f.to_csv(p, index=False)
    df = read_nse_index_file(p)
    assert len(df) == 2 and df.attrs["n_exact_duplicates"] == 1


def test_bad_close_raises(tmp_path):
    f = make_nse_frame(["2024-01-01", "2024-01-02"], [100, 101]).astype({"CLOSE": object})
    f.loc[1, "CLOSE"] = "n/a"
    p = tmp_path / "d.csv"
    f.to_csv(p, index=False)
    with pytest.raises(DataError, match="CLOSE"):
        read_nse_index_file(p)


def test_repo_csv_roundtrip(tmp_path):
    df = pd.DataFrame({"effective_date": pd.to_datetime(["2020-03-27", "2020-05-22"]),
                       "repo_rate_pct": [4.40, 4.00]})
    p = tmp_path / "repo.csv"
    write_repo_csv(df, p)
    pd.testing.assert_frame_equal(read_repo_csv(p), df)


def test_repo_out_of_range_raises(tmp_path):
    p = tmp_path / "repo.csv"
    p.write_text("effective_date,repo_rate_pct\n2020-01-01,40\n")
    with pytest.raises(DataError):
        read_repo_csv(p)


# ---------- calendar ----------
def test_gap_unverified_without_holidays(nse_csv):
    df = read_nse_index_file(nse_csv)
    g = build_gap_report(df["date"])
    assert g["date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-10", "2024-01-11"]
    assert set(g["classification"]) == {"unverified_nontrading"} and set(g["action"]) == {"none"}
    assert g["run_length"].tolist() == [2, 2]
    assert (apply_gap_fills(df, g)["is_filled"] == 0).all()   # nothing filled without a calendar


def test_gap_fill_with_holiday_calendar(nse_csv):
    df = read_nse_index_file(nse_csv)
    g = build_gap_report(df["date"], holidays=pd.DatetimeIndex(["2024-01-10"]))
    cls = dict(zip(g["date"].dt.strftime("%Y-%m-%d"), g["classification"]))
    assert cls == {"2024-01-10": "exchange_holiday", "2024-01-11": "data_gap"}
    filled = apply_gap_fills(df, g)
    row = filled[filled["date"] == "2024-01-11"].iloc[0]
    assert row["is_filled"] == 1
    assert row["close"] == df.loc[df["date"] == "2024-01-09", "close"].iloc[0]


def test_long_gap_not_filled():
    dates = pd.to_datetime(["2024-01-01", "2024-01-08"])  # Tue..Fri missing = run of 4
    g = build_gap_report(dates, holidays=pd.DatetimeIndex([]))
    assert set(g["action"]) == {"not_filled_too_long"} and g["run_length"].iloc[0] == 4


def test_run_spans_weekend():
    dates = pd.to_datetime(["2024-01-04", "2024-01-09"])  # Fri 05 + Mon 08 missing
    g = build_gap_report(dates)
    assert g["run_id"].nunique() == 1 and g["run_length"].iloc[0] == 2


# ---------- returns & flags ----------
def test_log_returns_exclude_filled_rows(nse_csv):
    df = read_nse_index_file(nse_csv)
    filled = apply_gap_fills(df, build_gap_report(df["date"], holidays=pd.DatetimeIndex([])))
    r = compute_log_returns(filled)
    assert len(r) == len(df) - 1                       # same count as without filled rows
    assert not r["date"].isin(filled.loc[filled.is_filled == 1, "date"]).any()
    np.testing.assert_allclose(r["log_ret"], np.diff(np.log(df["close"])))
    spanning = r[r["date"] == "2024-01-12"].iloc[0]
    assert spanning["span_days"] == 3 and str(spanning["prev_date"].date()) == "2024-01-09"


def test_simple_loss_identity():
    v = 0.05                     # log loss
    assert np.isclose(1 - np.exp(-v), 1 - 100 * np.exp(-v) / 100)
    assert 1 - np.exp(-v) < v    # simple loss is smaller than log loss for v > 0


def test_outlier_and_split_flags():
    rng = np.random.default_rng(42)
    r = rng.normal(0, 0.01, 2000)
    r[1000] = -0.20               # ~20 sigma, not a split ratio
    r[1500] = np.log(0.5)         # exact 1:2 split
    dates = pd.bdate_range("2015-01-01", periods=2000)
    ret = pd.DataFrame({"date": dates, "prev_date": dates - pd.Timedelta(days=1), "log_ret": r, "span_days": 1})
    f = return_flags(ret)
    out = set(f.loc[f.flag == "outlier_10sigma", "date"])
    assert dates[1000] in out and dates[1500] in out
    assert set(f.loc[f.flag == "split_suspect", "date"]) == {dates[1500]}


def test_price_flags_detect_problems():
    p = pd.DataFrame({"date": pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-08"]),
                      "open": [100, 100, 100], "high": [99, 101, 101], "low": [98, 99, 99],
                      "close": [100, 100, 100], "volume": [1, np.nan, 1], "is_filled": [0, 0, 0]})
    f = price_flags(p)
    got = set(zip(f["date"].dt.strftime("%Y-%m-%d"), f["flag"]))
    assert ("2024-01-05", "ohlc_inconsistent") in got
    assert ("2024-01-06", "weekend_session") in got and ("2024-01-06", "missing_volume") in got
    assert ("2024-01-08", "stale_close") in got


# ---------- DB + CLI ----------
def test_db_roundtrip_sqlite(tmp_path):
    con = dbm.connect(tmp_path / "t.db", force_sqlite=True)
    df = pd.DataFrame({"symbol": "NSEBANK", "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                       "prev_date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                       "log_ret": [0.01, -0.02], "span_days": [1, 1]})
    dbm.replace_rows(con, "returns", df, {"symbol": "NSEBANK"})
    dbm.replace_rows(con, "returns", df, {"symbol": "NSEBANK"})   # idempotent
    s = dbm.load_returns(con, "NSEBANK")
    assert len(s) == 2 and s.iloc[1] == -0.02


def test_cli_exit_codes(tmp_path, nse_csv):
    db = tmp_path / "x.db"
    assert main(["--asset", f"NSEBANK={nse_csv}", "--db", str(db), "--reports", str(tmp_path),
                 "--repo-csv", str(tmp_path / "none.csv")]) == 0
    assert main(["--asset", f"FOO={nse_csv}", "--db", str(db)]) == 2
    assert main(["--asset", f"NSEI={nse_csv}", "--db", str(db)]) == 2          # portfolio required
    assert main(["--asset", f"NSEBANK={tmp_path / 'missing.csv'}", "--db", str(db)]) == 3


# ---------- real-data integration (skipped if raw files are absent) ----------
@pytest.mark.skipif(not REAL_RBI.exists(), reason="RBI file not present")
def test_rbi_parse_known_values():
    repo = parse_rbi_policy_rates(REAL_RBI).set_index("effective_date")["repo_rate_pct"]
    assert repo[pd.Timestamp("2016-10-04")] == 6.25     # 25 bp cut, Oct 2016
    assert repo[pd.Timestamp("2020-05-22")] == 4.00     # COVID-era low
    assert pd.Timestamp("2017-04-06") not in repo.index  # repo shown as '-' (unchanged) that day


@pytest.mark.skipif(not REAL_BANK.exists(), reason="NIFTY Bank file not present")
def test_real_bank_file_end_to_end(tmp_path):
    rc = main(["--asset", f"NSEBANK={REAL_BANK}", "--rbi-xlsx", str(REAL_RBI),
               "--repo-csv", str(tmp_path / "repo.csv"), "--db", str(tmp_path / "r.db"),
               "--reports", str(tmp_path)])
    assert rc == 0
    con = dbm.connect(tmp_path / "r.db")
    n_px = dbm.query(con, "SELECT COUNT(*) n FROM prices WHERE symbol='NSEBANK'").n[0]
    n_r = dbm.query(con, "SELECT COUNT(*) n FROM returns WHERE symbol='NSEBANK'").n[0]
    assert n_r == n_px - 1
    crash = dbm.query(con, "SELECT flag FROM quality_flags WHERE date='2020-03-23'").flag.tolist()
    assert "outlier_10sigma" in crash       # COVID crash day is flagged but kept
    assert (tmp_path / "data_quality_report.md").exists()
