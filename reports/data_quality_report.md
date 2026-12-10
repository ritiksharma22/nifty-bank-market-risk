# Data-quality report (Phase 1)

Generated 2026-12-10 12:34 UTC by `risk1.data_pipeline`. Database backend: sqlite. Data are real NSE/RBI downloads, not simulated.

Holiday calendar supplied: no. Missing weekdays are therefore classed `unverified_nontrading` and are not filled.

## Inputs

| symbol   | file_name       | sha256                                                           |   n_rows | first_date   | last_date   |
|:---------|:----------------|:-----------------------------------------------------------------|---------:|:-------------|:------------|
| NSEBANK  | NIFTY_BANK.xlsx | 9db7699ec631bf2a700c495e043a1d0182c41aa35d9b5c744ad8b133e0f25b2d |     2477 | 2016-12-12   | 2026-12-09  |
| NSEI     | NIFTY_50.xlsx   | cfc31ec1b4c8f36bbcd7af0e9890f941dc4a624a9e5663c2c7ad07ff54d6a376 |     2477 | 2016-12-12   | 2026-12-09  |

## NSEBANK

Rows: 2477 (0 filled). Returns: 2476; min -0.1831, max 0.1000 (log).

Missing business days:

| classification        | action   |   days |   runs |   longest_run |
|:----------------------|:---------|-------:|-------:|--------------:|
| unverified_nontrading | none     |    140 |    138 |             2 |

Missing weekdays per year:

|   year |   missing_weekdays |
|-------:|-------------------:|
|   2017 |                 12 |
|   2018 |                 15 |
|   2019 |                 17 |
|   2020 |                 12 |
|   2021 |                 13 |
|   2022 |                 12 |
|   2023 |                 15 |
|   2024 |                 16 |
|   2025 |                 13 |
|   2026 |                 15 |

Flag counts:

| flag            |   n |
|:----------------|----:|
| missing_volume  |   8 |
| outlier_10sigma |   1 |
| weekend_session |   9 |

Notable flagged rows (kept, not deleted):

| date       | flag            | detail                      |
|:-----------|:----------------|:----------------------------|
| 2019-10-27 | weekend_session | special session on Sunday   |
| 2020-02-01 | weekend_session | special session on Saturday |
| 2020-03-23 | outlier_10sigma | r=-0.1831, z=-13.5          |
| 2020-11-14 | weekend_session | special session on Saturday |
| 2023-11-12 | weekend_session | special session on Sunday   |
| 2024-01-20 | weekend_session | special session on Saturday |
| 2024-05-18 | weekend_session | special session on Saturday |
| 2025-02-01 | weekend_session | special session on Saturday |
| 2026-02-01 | weekend_session | special session on Sunday   |
| 2026-11-08 | weekend_session | special session on Sunday   |

## NSEI

Rows: 2477 (0 filled). Returns: 2476; min -0.1390, max 0.0840 (log).

Missing business days:

| classification        | action   |   days |   runs |   longest_run |
|:----------------------|:---------|-------:|-------:|--------------:|
| unverified_nontrading | none     |    140 |    138 |             2 |

Missing weekdays per year:

|   year |   missing_weekdays |
|-------:|-------------------:|
|   2017 |                 12 |
|   2018 |                 15 |
|   2019 |                 17 |
|   2020 |                 12 |
|   2021 |                 13 |
|   2022 |                 12 |
|   2023 |                 15 |
|   2024 |                 16 |
|   2025 |                 13 |
|   2026 |                 15 |

Flag counts:

| flag            |   n |
|:----------------|----:|
| outlier_10sigma |   1 |
| stale_close     |   2 |
| weekend_session |   9 |

Notable flagged rows (kept, not deleted):

| date       | flag            | detail                      |
|:-----------|:----------------|:----------------------------|
| 2019-10-27 | weekend_session | special session on Sunday   |
| 2020-02-01 | weekend_session | special session on Saturday |
| 2020-03-23 | outlier_10sigma | r=-0.1390, z=-13.6          |
| 2020-11-14 | weekend_session | special session on Saturday |
| 2023-11-12 | weekend_session | special session on Sunday   |
| 2024-01-20 | weekend_session | special session on Saturday |
| 2024-05-18 | weekend_session | special session on Saturday |
| 2025-02-01 | weekend_session | special session on Saturday |
| 2026-02-01 | weekend_session | special session on Sunday   |
| 2026-11-08 | weekend_session | special session on Sunday   |

## Repo rate

73 repo-rate change dates loaded (2001-04-27 to 2026-12-04). Changes since 2016:

| effective_date   |   repo_rate_pct |
|:-----------------|----------------:|
| 2016-04-05       |            6.5  |
| 2016-10-04       |            6.25 |
| 2017-08-02       |            6    |
| 2018-06-06       |            6.25 |
| 2018-08-01       |            6.5  |
| 2019-02-07       |            6.25 |
| 2019-04-04       |            6    |
| 2019-06-06       |            5.75 |
| 2019-08-07       |            5.4  |
| 2019-10-04       |            5.15 |
| 2020-03-27       |            4.4  |
| 2020-04-17       |            4.4  |
| 2020-05-22       |            4    |
| 2022-05-04       |            4.4  |
| 2022-06-08       |            4.9  |
| 2022-08-05       |            5.4  |
| 2022-09-30       |            5.9  |
| 2022-12-07       |            6.25 |
| 2023-02-08       |            6.5  |
| 2025-02-07       |            6.25 |
| 2025-04-09       |            6    |
| 2025-06-06       |            5.5  |
| 2025-12-05       |            5.25 |
| 2026-10-07       |            5.5  |
| 2026-12-04       |            6    |
