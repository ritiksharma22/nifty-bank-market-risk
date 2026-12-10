"""Project-wide constants. Every phase imports from here; nothing is hard-coded elsewhere."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
SQL_SCHEMA: Path = PROJECT_ROOT / "sql" / "schema.sql"
DEFAULT_DB: Path = DATA_DIR / "risk.db"
REPO_CSV: Path = DATA_DIR / "repo_rate.csv"

# Modelling conventions (fixed by the project brief)
SEED: int = 42
N_MC_PATHS: int = 10_000
CONF_LEVELS: list[float] = [0.95, 0.99]
N_REGIMES: int = 2
TRADING_DAYS: int = 252  # annualise volatility with sqrt(252)

# Data-quality conventions
MAX_FILL_GAP: int = 3          # fill only runs of <= 3 consecutive missing business days
OUTLIER_SIGMA: float = 10.0    # flag |r - mean| > 10 * std
SPLIT_RATIOS: tuple[float, ...] = (2, 3, 4, 5, 10)
SPLIT_TOL: float = 0.03        # price ratio within 3% of a split ratio
SPLIT_MIN_ABS_RET: float = 0.20

# Symbols: internal name -> Yahoo ticker (for documentation and the optional yfinance path)
SYMBOLS: dict[str, str] = {"NSEBANK": "^NSEBANK", "NSEI": "^NSEI"}
PORTFOLIO_SYMBOL: str = "NSEBANK"
BENCHMARK_SYMBOL: str = "NSEI"
