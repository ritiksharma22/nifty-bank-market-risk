-- Project 1 schema. Portable across DuckDB and SQLite (ISO-8601 TEXT dates).

CREATE TABLE IF NOT EXISTS prices (
    symbol       TEXT    NOT NULL,
    date         TEXT    NOT NULL,
    open         REAL,
    high         REAL,
    low          REAL,
    close        REAL    NOT NULL,
    volume       REAL,
    turnover_cr  REAL,
    is_filled    INTEGER NOT NULL DEFAULT 0,   -- 1 = synthetic row from gap filling; excluded from returns
    source       TEXT    NOT NULL,
    PRIMARY KEY (symbol, date)
);

-- Log returns between consecutive NON-filled observations: r_t = ln(P_t / P_prev)
CREATE TABLE IF NOT EXISTS returns (
    symbol     TEXT    NOT NULL,
    date       TEXT    NOT NULL,
    prev_date  TEXT    NOT NULL,
    log_ret    REAL    NOT NULL,
    span_days  INTEGER NOT NULL,              -- calendar days between prev_date and date
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS quality_flags (
    symbol  TEXT NOT NULL,
    date    TEXT NOT NULL,
    flag    TEXT NOT NULL,
    detail  TEXT,
    PRIMARY KEY (symbol, date, flag)
);

-- One row per missing business day inside the observed range
CREATE TABLE IF NOT EXISTS calendar_gaps (
    symbol          TEXT    NOT NULL,
    date            TEXT    NOT NULL,
    run_id          INTEGER NOT NULL,
    run_length      INTEGER NOT NULL,
    classification  TEXT    NOT NULL,         -- exchange_holiday | data_gap | unverified_nontrading
    action          TEXT    NOT NULL,         -- none | filled | not_filled_too_long
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS repo_rate (
    effective_date  TEXT PRIMARY KEY,
    repo_rate_pct   REAL NOT NULL,
    source          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingest_log (
    run_utc     TEXT    NOT NULL,
    symbol      TEXT    NOT NULL,
    file_name   TEXT    NOT NULL,
    sha256      TEXT    NOT NULL,
    n_rows      INTEGER NOT NULL,
    first_date  TEXT,
    last_date   TEXT
);
