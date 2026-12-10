"""Phase 1 entry point: ingest -> calendar/gap report -> fill short gaps -> returns -> flags -> DB -> report.

Usage:
    python -m risk1.data_pipeline --asset NSEBANK=data/raw/NIFTY_BANK.xlsx \
        [--asset NSEI=data/raw/NIFTY_50.xlsx] [--rbi-xlsx data/raw/RBI_policy_rates.xlsx] \
        [--holidays data/raw/nse_holidays.csv] [--db data/risk.db] [--reports reports]

Exit codes: 0 ok, 2 bad arguments / missing required input, 3 data validation failure.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from risk1 import DataError
from risk1 import db as dbm
from risk1.config import (BENCHMARK_SYMBOL, DEFAULT_DB, MAX_FILL_GAP, OUTLIER_SIGMA,
                          PORTFOLIO_SYMBOL, REPO_CSV, REPORTS_DIR, SYMBOLS)
from risk1.ingest import (parse_rbi_policy_rates, read_nse_index_file, read_repo_csv,
                          sha256_of, write_repo_csv)
from risk1.quality import compute_log_returns, price_flags, return_flags
from risk1.trading_calendar import apply_gap_fills, build_gap_report, read_holidays


def process_asset(con, symbol: str, path: Path, holidays: pd.DatetimeIndex | None) -> dict:
    """Run the full data layer for one price file and write it to the DB. Returns a summary dict."""
    prices = read_nse_index_file(path)
    gaps = build_gap_report(prices["date"], holidays)
    prices = apply_gap_fills(prices, gaps)
    rets = compute_log_returns(prices)
    flags = pd.concat([price_flags(prices), return_flags(rets)], ignore_index=True)
    flags = flags.drop_duplicates(subset=["date", "flag"])

    p = prices.assign(symbol=symbol, source=f"NSE file {path.name}")
    dbm.replace_rows(con, "prices", p[["symbol", "date", "open", "high", "low", "close", "volume",
                                       "turnover_cr", "is_filled", "source"]], {"symbol": symbol})
    dbm.replace_rows(con, "returns", rets.assign(symbol=symbol)[
        ["symbol", "date", "prev_date", "log_ret", "span_days"]], {"symbol": symbol})
    dbm.replace_rows(con, "quality_flags", flags.assign(symbol=symbol)[
        ["symbol", "date", "flag", "detail"]], {"symbol": symbol})
    dbm.replace_rows(con, "calendar_gaps", gaps.assign(symbol=symbol)[
        ["symbol", "date", "run_id", "run_length", "classification", "action"]], {"symbol": symbol})
    dbm.append_rows(con, "ingest_log", pd.DataFrame([{
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "symbol": symbol, "file_name": path.name, "sha256": sha256_of(path),
        "n_rows": int((prices["is_filled"] == 0).sum()),
        "first_date": prices["date"].min(), "last_date": prices["date"].max()}]))
    return {"symbol": symbol, "n_exact_duplicates": prices.attrs.get("n_exact_duplicates", 0)}


def load_repo(con, rbi_xlsx: Path | None, repo_csv: Path) -> int | None:
    """Convert the RBI table to data/repo_rate.csv if given, then load the CSV. None if absent."""
    if rbi_xlsx is not None:
        write_repo_csv(parse_rbi_policy_rates(rbi_xlsx), repo_csv)
        src = f"RBI table {rbi_xlsx.name} via {repo_csv.name}"
    elif repo_csv.exists():
        src = f"user CSV {repo_csv.name}"
    else:
        warnings.warn(f"Repo-rate CSV missing ({repo_csv}); repo overlay will be skipped.", stacklevel=2)
        return None
    repo = read_repo_csv(repo_csv).assign(source=src)
    return dbm.replace_rows(con, "repo_rate", repo)


def write_quality_report(con, out_dir: Path, holidays_supplied: bool) -> Path:
    """Markdown data-quality report and gap CSV. Every number is queried from the DB."""
    out_dir.mkdir(parents=True, exist_ok=True)
    q = lambda sql, *a: dbm.query(con, sql, list(a))  # noqa: E731
    gaps = q("SELECT * FROM calendar_gaps ORDER BY symbol, date")
    gaps.to_csv(out_dir / "gap_report.csv", index=False)

    lines = ["# Data-quality report (Phase 1)", "",
             f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `risk1.data_pipeline`. "
             f"Database backend: {dbm.backend_name()}. Data are real NSE/RBI downloads, not simulated.", ""]
    lines.append(f"Holiday calendar supplied: {'yes' if holidays_supplied else 'no'}. "
                 + ("" if holidays_supplied else
                    "Missing weekdays are therefore classed `unverified_nontrading` and are not filled."))
    lines.append("")
    log = q("SELECT symbol, file_name, sha256, n_rows, first_date, last_date FROM ingest_log "
            "WHERE rowid IN (SELECT MAX(rowid) FROM ingest_log GROUP BY symbol) ORDER BY symbol")
    lines += ["## Inputs", "", log.to_markdown(index=False), ""]

    for sym in log["symbol"]:
        s = q("SELECT COUNT(*) n, SUM(is_filled) filled FROM prices WHERE symbol=?", sym).iloc[0]
        r = q("SELECT COUNT(*) n, MIN(log_ret) mn, MAX(log_ret) mx FROM returns WHERE symbol=?", sym).iloc[0]
        lines += [f"## {sym}", "",
                  f"Rows: {int(s.n)} ({int(s.filled or 0)} filled). Returns: {int(r.n)}; "
                  f"min {r.mn:.4f}, max {r.mx:.4f} (log).", ""]
        g = q("SELECT classification, action, COUNT(*) days, COUNT(DISTINCT run_id) runs, "
              "MAX(run_length) longest_run FROM calendar_gaps WHERE symbol=? "
              "GROUP BY classification, action", sym)
        lines += ["Missing business days:", "", g.to_markdown(index=False) if len(g) else "none", ""]
        gy = q("SELECT substr(date,1,4) year, COUNT(*) missing_weekdays FROM calendar_gaps "
               "WHERE symbol=? GROUP BY year ORDER BY year", sym)
        if len(gy):
            lines += ["Missing weekdays per year:", "", gy.to_markdown(index=False), ""]
        f = q("SELECT flag, COUNT(*) n FROM quality_flags WHERE symbol=? GROUP BY flag ORDER BY flag", sym)
        lines += ["Flag counts:", "", f.to_markdown(index=False) if len(f) else "none", ""]
        notable = q("SELECT date, flag, detail FROM quality_flags WHERE symbol=? AND flag IN "
                    "('outlier_10sigma','split_suspect','ohlc_inconsistent','nonpositive_price',"
                    "'weekend_session','long_span_return') ORDER BY date", sym)
        if len(notable):
            lines += ["Notable flagged rows (kept, not deleted):", "", notable.to_markdown(index=False), ""]

    repo = q("SELECT effective_date, repo_rate_pct FROM repo_rate ORDER BY effective_date")
    if len(repo):
        recent = repo[repo["effective_date"] >= "2016-01-01"]
        lines += ["## Repo rate", "", f"{len(repo)} repo-rate change dates loaded "
                  f"({repo.effective_date.iloc[0]} to {repo.effective_date.iloc[-1]}). Changes since 2016:", "",
                  recent.to_markdown(index=False), ""]
    else:
        lines += ["## Repo rate", "", "Not loaded (CSV missing). EDA overlay will be skipped.", ""]
    path = out_dir / "data_quality_report.md"
    path.write_text("\n".join(lines))
    return path


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Project 1 data layer")
    ap.add_argument("--asset", action="append", required=True, metavar="SYMBOL=PATH",
                    help=f"price file per symbol; known symbols {list(SYMBOLS)}")
    ap.add_argument("--rbi-xlsx", type=Path, default=None, help="RBI policy-rate table (xlsx)")
    ap.add_argument("--repo-csv", type=Path, default=REPO_CSV)
    ap.add_argument("--holidays", type=Path, default=None, help="optional NSE holiday CSV (column 'date')")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--reports", type=Path, default=REPORTS_DIR)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    assets: dict[str, Path] = {}
    for spec in args.asset:
        if "=" not in spec:
            print(f"ERROR: --asset must be SYMBOL=PATH, got {spec!r}", file=sys.stderr)
            return 2
        sym, p = spec.split("=", 1)
        if sym not in SYMBOLS:
            print(f"ERROR: unknown symbol {sym!r}; expected one of {list(SYMBOLS)}", file=sys.stderr)
            return 2
        assets[sym] = Path(p)
    if PORTFOLIO_SYMBOL not in assets:
        print(f"ERROR: portfolio series {PORTFOLIO_SYMBOL} is required", file=sys.stderr)
        return 2
    if BENCHMARK_SYMBOL not in assets:
        print(f"WARNING: benchmark {BENCHMARK_SYMBOL} not supplied; benchmark-relative outputs "
              "will be unavailable until it is loaded.", file=sys.stderr)
    try:
        holidays = read_holidays(args.holidays) if args.holidays else None
        con = dbm.connect(args.db)
        for sym, path in assets.items():
            process_asset(con, sym, path, holidays)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            load_repo(con, args.rbi_xlsx, args.repo_csv)
        for w in caught:
            print(f"WARNING: {w.message}", file=sys.stderr)
        report = write_quality_report(con, args.reports, holidays is not None)
        con.close()
    except DataError as exc:
        print(f"DATA ERROR: {exc}", file=sys.stderr)
        return 3
    print(f"OK: db={args.db} ({dbm.backend_name()}), report={report}, "
          f"max fill gap={MAX_FILL_GAP} bdays, outlier threshold={OUTLIER_SIGMA:g} sigma")
    return 0


if __name__ == "__main__":
    sys.exit(main())
