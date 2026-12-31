# Empirical inputs

The source files were staged in `/tmp/sota-data/` on 2026-12-25. Counts exclude headers. Both small files are byte copies. The industry file was compressed with `gzip -nc` without editing the CSV. Dates describe the data vintage. The staging directory did not include download logs or upstream revision identifiers.

| Committed file | Vintage | Rows | Columns | SHA-256 of committed bytes |
|---|---|---:|---:|---|
| mroz.csv | 1975 earnings, 1976 interview | 753 | 22 |  d3337cd32d7845484b6924b03dfc8408a89769139baacea23447bfa6243d5c90 |
| sipp1991_401k.csv | 1991 SIPP | 9915 | 14 | d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4 |
| ff49_daily_2000_2026.csv.gz | 2000-01-03 through 2026-10-30 | 6748 | 50 | 4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33 |

* [Wooldridge Mroz documentation](https://rdrr.io/cran/wooldridge/man/mroz.html) describes the PSID sample from T. A. Mroz (1987). The staged file is `mroz.csv`. Complete cases on log wage, education, father's education, experience and squared experience leave 428 records.
* [401(k) study and variable definitions](https://docs.doubleml.org/stable/examples/R_double_ml_pension.html) describe the SIPP extract. The staged file is `sipp1991_401k.csv`. The benchmark divides net financial assets by 1,000 and retains all rows.
* [Kenneth R. French Data Library, 49 industry portfolios](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/det_49_ind_port.html) describes the daily series. Staged `ff49_daily_2000_2026.csv` has SHA-256 `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`. Values are decimal returns. The benchmark converts them to percent, constructs 12 trading-day lags separately within each industry and averages the other 48 industries on the outcome date. It uses all 49 × (6,748 − 12) eligible outcomes once.

[Workload definitions](../benchmarks/workloads.py) determine the exact control order. [Results](../benchmarks/results.json) also record the packed inputs. The separate `manifest.json` covers only generated binary regression-test fixtures. Those fixtures do not enter the timings.
