"""Log returns and data-quality flags. Flags annotate rows; nothing is ever deleted."""
from __future__ import annotations

import numpy as np
import pandas as pd

from risk1 import DataError
from risk1.config import OUTLIER_SIGMA, SPLIT_MIN_ABS_RET, SPLIT_RATIOS, SPLIT_TOL

FLAG_COLUMNS = ["date", "flag", "detail"]


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """r_t = ln(P_t / P_prev) using only real (non-filled) rows.

    Filled rows are excluded, so a return never starts or ends on a synthetic price.
    Returns columns: date, prev_date, log_ret, span_days.
    """
    if (prices["close"] <= 0).any():
        raise DataError("compute_log_returns: non-positive close prices present")
    real = prices.loc[prices.get("is_filled", 0) == 0, ["date", "close"]].sort_values("date")
    if len(real) < 2:
        raise DataError("compute_log_returns: need at least two real observations")
    r = pd.DataFrame({
        "date": real["date"].to_numpy()[1:],
        "prev_date": real["date"].to_numpy()[:-1],
        "log_ret": np.diff(np.log(real["close"].to_numpy())),
    })
    r["span_days"] = (r["date"] - r["prev_date"]).dt.days.astype(int)
    return r


def _flags(dates, flag: str, details) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(list(dates)), "flag": flag, "detail": list(details)},
                        columns=FLAG_COLUMNS)


def price_flags(prices: pd.DataFrame) -> pd.DataFrame:
    """Row-level checks on the price table."""
    p = prices
    parts = []
    m = (p["close"] <= 0) | (p[["open", "high", "low"]] <= 0).any(axis=1)
    parts.append(_flags(p.loc[m, "date"], "nonpositive_price", ["price <= 0"] * int(m.sum())))

    has_ohlc = p[["open", "high", "low"]].notna().all(axis=1)
    hi_bad = p["high"] < p[["open", "close"]].max(axis=1)
    lo_bad = p["low"] > p[["open", "close"]].min(axis=1)
    m = has_ohlc & (hi_bad | lo_bad)
    parts.append(_flags(p.loc[m, "date"], "ohlc_inconsistent", ["high/low do not bracket open/close"] * int(m.sum())))

    real = p.get("is_filled", pd.Series(0, index=p.index)) == 0
    m = real & p["volume"].isna()
    parts.append(_flags(p.loc[m, "date"], "missing_volume", ["volume/turnover blank in source"] * int(m.sum())))

    m = p["date"].dt.dayofweek >= 5
    parts.append(_flags(p.loc[m, "date"], "weekend_session",
                        [f"special session on {d:%A}" for d in p.loc[m, "date"]]))

    if "is_filled" in p:
        m = p["is_filled"] == 1
        parts.append(_flags(p.loc[m, "date"], "filled_gap", ["previous close carried; excluded from returns"] * int(m.sum())))

    rp = p.loc[real].sort_values("date")
    m = rp["close"].eq(rp["close"].shift())
    parts.append(_flags(rp.loc[m, "date"], "stale_close", ["close equals previous close"] * int(m.sum())))
    return pd.concat([x for x in parts if len(x)], ignore_index=True) if any(len(x) for x in parts) \
        else pd.DataFrame(columns=FLAG_COLUMNS)


def return_flags(returns: pd.DataFrame, sigma: float = OUTLIER_SIGMA) -> pd.DataFrame:
    """Flag 10-sigma outliers and possible split/rebasing jumps.

    The z-score uses full-sample mean and std. This is a data-QC flag only, never a model
    input, so the full-sample statistics do not create look-ahead in any forecast.
    """
    r = returns["log_ret"]
    mu, sd = float(r.mean()), float(r.std(ddof=1))
    if sd <= 0 or not np.isfinite(sd):
        raise DataError("return_flags: degenerate return standard deviation")
    z = (r - mu) / sd
    parts = []
    m = z.abs() > sigma
    parts.append(_flags(returns.loc[m, "date"], f"outlier_{sigma:g}sigma",
                        [f"r={v:.4f}, z={zz:.1f}" for v, zz in zip(r[m], z[m])]))

    ratio = np.exp(r)
    targets = np.array([*SPLIT_RATIOS, *(1 / np.array(SPLIT_RATIOS))])
    near = np.abs(ratio.to_numpy()[:, None] / targets[None, :] - 1).min(axis=1) <= SPLIT_TOL
    m = near & (r.abs() >= SPLIT_MIN_ABS_RET)
    parts.append(_flags(returns.loc[m, "date"], "split_suspect",
                        [f"price ratio {v:.3f}" for v in ratio[m]]))

    m = returns["span_days"] > 5
    parts.append(_flags(returns.loc[m, "date"], "long_span_return",
                        [f"spans {d} calendar days" for d in returns.loc[m, "span_days"]]))
    nonempty = [x for x in parts if len(x)]
    return pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame(columns=FLAG_COLUMNS)
