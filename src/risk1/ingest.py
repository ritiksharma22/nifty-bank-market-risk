"""Readers for the raw inputs: NSE index history (CSV/XLSX) and the RBI policy-rate table.

All readers return canonical DataFrames and raise ``DataError`` on anything they cannot
interpret. Nothing is guessed: unparseable dates or non-numeric prices stop the run.
"""
from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from risk1 import DataError

PRICE_COLUMNS = ["date", "open", "high", "low", "close", "volume", "turnover_cr"]

# NSE export headers (after strip + upper) -> canonical names
_NSE_HEADER_MAP = {
    "DATE": "date",
    "OPEN": "open",
    "HIGH": "high",
    "LOW": "low",
    "CLOSE": "close",
    "SHARES TRADED": "volume",
    "TURNOVER (INR CR)": "turnover_cr",
    "TURNOVER (RS. CR)": "turnover_cr",
}
_DATE_FORMATS = ("%d-%b-%Y", "%d %b %Y", "%Y-%m-%d", "%d-%m-%Y")


def _read_excel(path: Path, **kw) -> pd.DataFrame:
    """pd.read_excel without openpyxl's cosmetic 'no default style' warning (NSE/RBI exports trigger it)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style")
        return pd.read_excel(path, **kw)


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file (recorded in ingest_log for reproducibility)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_dates(raw: pd.Series) -> pd.Series:
    """Parse a date column trying explicit formats only; raise if any value fails."""
    if pd.api.types.is_datetime64_any_dtype(raw):
        return pd.to_datetime(raw).dt.normalize()
    text = raw.astype(str).str.strip()
    for fmt in _DATE_FORMATS:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        if parsed.notna().all():
            return parsed
    bad = text[pd.to_datetime(text, format=_DATE_FORMATS[0], errors="coerce").isna()].head(3).tolist()
    raise DataError(f"Unparseable dates (tried {_DATE_FORMATS}); examples: {bad}")


def read_nse_index_file(path: str | Path) -> pd.DataFrame:
    """Read an NSE 'Historical Data' export (CSV or XLSX) into canonical columns.

    Returns columns ``PRICE_COLUMNS`` sorted by date. Exact duplicate rows are collapsed
    (reported via ``attrs['n_exact_duplicates']``); conflicting duplicates raise.
    """
    path = Path(path)
    if not path.exists():
        raise DataError(f"Price file not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = _read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise DataError(f"Unsupported price file type: {path.suffix}")

    df.columns = [str(c).strip().upper() for c in df.columns]
    missing = [h for h in ("DATE", "CLOSE") if h not in df.columns]
    if missing:
        raise DataError(f"{path.name}: required columns missing {missing}; found {list(df.columns)}")
    df = df.rename(columns={k: v for k, v in _NSE_HEADER_MAP.items() if k in df.columns})
    for col in PRICE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[PRICE_COLUMNS].copy()

    df["date"] = _parse_dates(df["date"])
    for col in PRICE_COLUMNS[1:]:
        numeric = pd.to_numeric(df[col].astype(str).str.replace(",", "").str.strip()
                                .replace({"-": None, "nan": None, "None": None}), errors="coerce")
        df[col] = numeric
    if df["close"].isna().any():
        bad = df.loc[df["close"].isna(), "date"].dt.date.tolist()[:5]
        raise DataError(f"{path.name}: non-numeric or missing CLOSE on {bad}")

    n_before = len(df)
    df = df.drop_duplicates()
    n_exact_dup = n_before - len(df)
    if df["date"].duplicated().any():
        dups = df.loc[df["date"].duplicated(keep=False), "date"].dt.date.unique()[:5].tolist()
        raise DataError(f"{path.name}: conflicting rows for the same date: {dups}")
    df = df.sort_values("date").reset_index(drop=True)
    df.attrs["n_exact_duplicates"] = n_exact_dup
    return df


def parse_rbi_policy_rates(path: str | Path) -> pd.DataFrame:
    """Extract the repo-rate change history from the RBI 'Major Monetary Policy Rates' table.

    The RBI sheet lists one row per change in ANY policy rate; '-' means 'no change'.
    We keep only rows where the Repo column holds a number, giving a step function of
    (effective_date, repo_rate_pct). Raises ``DataError`` if the layout is not recognised.
    """
    path = Path(path)
    if not path.exists():
        raise DataError(f"RBI file not found: {path}")
    raw = _read_excel(path, header=None)

    def _find(pred) -> tuple[int, int]:
        for r in range(min(len(raw), 40)):
            for c in range(raw.shape[1]):
                v = raw.iat[r, c]
                if isinstance(v, str) and pred(v.strip().lower()):
                    return r, c
        raise DataError(f"{path.name}: RBI table layout not recognised")

    date_row, date_col = _find(lambda s: s.startswith("effective date"))
    repo_row, repo_col = _find(lambda s: s == "repo")
    start = max(date_row, repo_row) + 1

    def _is_column_number_row(r: int) -> bool:
        """RBI tables put a '1, 2, 3, ...' column-index row under the header."""
        vals = [v for v in raw.iloc[r, date_col:].tolist() if not pd.isna(v)]
        try:
            nums = [int(str(v).strip()) for v in vals]
        except ValueError:
            return False
        return len(nums) >= 3 and nums == list(range(nums[0], nums[0] + len(nums)))

    out = []
    for r in range(start, len(raw)):
        if _is_column_number_row(r):
            continue
        d, v = raw.iat[r, date_col], raw.iat[r, repo_col]
        if isinstance(v, (int, float)) and not pd.isna(v):
            ts = pd.to_datetime(d, errors="coerce")
            if pd.isna(ts):
                raise DataError(f"{path.name}: numeric repo {v} with unparseable date {d!r} (sheet row {r + 1})")
            out.append((ts.normalize(), float(v)))
    if not out:
        raise DataError(f"{path.name}: no numeric repo-rate rows found")
    df = pd.DataFrame(out, columns=["effective_date", "repo_rate_pct"])
    df = df.sort_values("effective_date").reset_index(drop=True)
    validate_repo(df, path.name)
    return df


def validate_repo(df: pd.DataFrame, label: str = "repo") -> None:
    """Hard checks on a repo-rate table."""
    if set(df.columns) != {"effective_date", "repo_rate_pct"}:
        raise DataError(f"{label}: expected columns effective_date, repo_rate_pct; got {list(df.columns)}")
    if df["effective_date"].duplicated().any():
        raise DataError(f"{label}: duplicate effective dates")
    if not df["repo_rate_pct"].between(0, 25).all():
        raise DataError(f"{label}: repo rate outside 0-25%")


def write_repo_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Write the canonical repo CSV (the project's single manual input)."""
    out = df.copy()
    out["effective_date"] = out["effective_date"].dt.strftime("%Y-%m-%d")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def read_repo_csv(path: str | Path) -> pd.DataFrame:
    """Read data/repo_rate.csv (columns effective_date, repo_rate_pct)."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"Repo CSV not found: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    try:
        df["effective_date"] = pd.to_datetime(df["effective_date"], format="%Y-%m-%d")
        df["repo_rate_pct"] = pd.to_numeric(df["repo_rate_pct"], errors="raise")
    except (KeyError, ValueError) as exc:
        raise DataError(f"{path.name}: {exc}") from exc
    validate_repo(df, path.name)
    return df.sort_values("effective_date").reset_index(drop=True)
