"""Database access. DuckDB if installed, otherwise SQLite (stdlib). Same schema for both."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from risk1.config import SQL_SCHEMA

try:  # pragma: no cover - depends on environment
    import duckdb  # type: ignore
except ImportError:  # pragma: no cover
    duckdb = None


def backend_name() -> str:
    """Name of the backend that ``connect`` will use."""
    return "duckdb" if duckdb is not None else "sqlite"


def connect(path: str | Path, force_sqlite: bool = False) -> Any:
    """Open the database and apply the schema (idempotent)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = SQL_SCHEMA.read_text()
    if duckdb is not None and not force_sqlite:
        con = duckdb.connect(str(path))
        for stmt in filter(str.strip, schema.split(";")):
            con.execute(stmt)
    else:
        con = sqlite3.connect(str(path))
        con.executescript(schema)
    return con


def _to_sql_value(v: Any) -> Any:
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
        return None
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return None if np.isnan(v) else float(v)
    return v


def replace_rows(con: Any, table: str, df: pd.DataFrame, where: dict[str, Any] | None = None) -> int:
    """Delete rows matching ``where`` (or all rows) then insert ``df``. One transaction."""
    cols = list(df.columns)
    rows = [tuple(_to_sql_value(v) for v in rec) for rec in df.itertuples(index=False, name=None)]
    cur = con.cursor()
    cur.execute("BEGIN")
    try:
        if where:
            clause = " AND ".join(f"{k} = ?" for k in where)
            cur.execute(f"DELETE FROM {table} WHERE {clause}", list(where.values()))
        else:
            cur.execute(f"DELETE FROM {table}")
        if rows:
            ph = ", ".join("?" for _ in cols)
            cur.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({ph})", rows)
        cur.execute("COMMIT")
    except Exception:
        cur.execute("ROLLBACK")
        raise
    return len(rows)


def append_rows(con: Any, table: str, df: pd.DataFrame) -> None:
    """Plain insert (used for the ingest log)."""
    cols = list(df.columns)
    rows = [tuple(_to_sql_value(v) for v in rec) for rec in df.itertuples(index=False, name=None)]
    ph = ", ".join("?" for _ in cols)
    con.cursor().executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({ph})", rows)
    con.commit()


def query(con: Any, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
    """Run a SELECT and return a DataFrame."""
    cur = con.cursor()
    cur.execute(sql, params or [])
    names = [d[0] for d in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=names)


def load_returns(con: Any, symbol: str) -> pd.Series:
    """Daily log returns for ``symbol`` as a date-indexed Series (used by later phases)."""
    df = query(con, "SELECT date, log_ret FROM returns WHERE symbol = ? ORDER BY date", [symbol])
    if df.empty:
        raise LookupError(f"No returns for symbol {symbol!r} in database")
    return pd.Series(df["log_ret"].to_numpy(), index=pd.to_datetime(df["date"]), name=symbol)
