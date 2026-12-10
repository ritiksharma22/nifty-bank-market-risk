"""Shared fixtures: small synthetic NSE-format files so unit tests never need real data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def make_nse_frame(dates: list[str], closes: list[float]) -> pd.DataFrame:
    """Build a frame in NSE export layout (headers and date format as NSE writes them)."""
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "DATE": [pd.Timestamp(d).strftime("%d-%b-%Y") for d in dates],
        "OPEN": c, "HIGH": c * 1.01, "LOW": c * 0.99, "CLOSE": c,
        "SHARES TRADED": 1000.0, "TURNOVER (INR CR)": 1.0,
    })


@pytest.fixture
def nse_csv(tmp_path: Path) -> Path:
    """Mon 2024-01-01 .. Fri 2024-01-19 with Wed 01-10 and Thu 01-11 missing (a 2-day hole)."""
    days = pd.bdate_range("2024-01-01", "2024-01-19")
    days = [d for d in days if d.strftime("%Y-%m-%d") not in {"2024-01-10", "2024-01-11"}]
    closes = 100 * np.exp(np.cumsum(np.r_[0, np.full(len(days) - 1, 0.01)]))
    p = tmp_path / "nse.csv"
    make_nse_frame([d.strftime("%Y-%m-%d") for d in days], closes).to_csv(p, index=False)
    return p
