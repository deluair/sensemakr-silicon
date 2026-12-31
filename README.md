# sensemakr-silicon

Estimate how much unmeasured confounding would change a regression result. The Python CLI fits named columns from CSV or JSON and returns a JSON report. A separate 16,638-byte Apple Silicon executable computes classical OLS, single-instrument IV and Oster sensitivity from packed data. Python emits the signed Mach-O directly, with no assembler, linker or runtime library.

## What the data show

* **Mroz** uses log wages for 428 women with observed wages. The OLS slope per year of schooling is 0.10749 conditional on experience and experience squared. Instrumenting schooling with father's education gives 0.07023. Its Anderson–Rubin (AR) interval already contains zero, so the IV significance RV is zero despite a first-stage F of 87.74.
* **SIPP 1991** regresses net financial assets in thousands of dollars on 401(k) participation, controlling for age, income, family size, education, defined benefit coverage, marriage, dual earnings, IRA participation and home ownership. Eligibility instruments participation. The OLS difference is $11,601 and the IV difference is $8,502. An omitted variable explaining 8.30% of residual participation variance and 8.30% of residual outcome variance could erase the OLS difference in the adverse direction.
* **FF49** pools daily industry returns in percent. The slope on yesterday's own return changes from −0.02267 in the short regression to +0.00276 with lags 2–12 and the contemporaneous mean of the other 48 industries. A partial R² of about 0.39% on both axes suffices to remove that conditional slope. Overlapping histories and shared market shocks make the classical SE illustrative.

These are sensitivity exercises. Neither instrument validity nor a causal effect follows from the first stage. The [manifest](data/MANIFEST.md) specifies the data and the [workloads](benchmarks/workloads.py) specify each model. Tables use classical SEs, q = 1, α = 0.05, δ = 1 and Rmax = min(1, 1.3 × full R²). The displayed Oster root is the one closest to OLS. Other roots can be far away.

<!-- measured:start -->
| Sample | n | OLS | SE | Partial R² | RV₁ | RV₁,₀.₀₅ | Oster β* | δ to zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mroz | 428 | 0.107490 | 0.014146 | 0.119847 | 0.307153 | 0.238597 | 0.106075 | 16.443138 |
| sipp | 9,915 | 11.600888 | 1.345117 | 0.007454 | 0.082988 | 0.064759 | 5.575865 | 1.825991 |
| ff49 | 330,064 | 0.002762 | 0.001229 | 0.000015 | 0.003905 | 0.000500 | 0.010423 | -0.360812 |

| Sample | IV | SE | First-stage F | 95% AR interval | IV RV₁ | IV RV₁,₀.₀₅ |
|---|---:|---:|---:|---:|---:|---:|
| mroz | 0.070226 | 0.034443 | 87.741 | [-0.001118, 0.137427] | 0.089747 | 0.000000 |
| sipp | 8.502323 | 1.798288 | 12594.964 | [4.974626, 12.025724] | 0.046287 | 0.027318 |

## Same-host compute times

Apple M4, macOS 27.3.1, 10 cores, 16 GiB. Medians of 9 runs after one warm-up. Speedup divides each reference median by the ARM64 median. Errors are relative to the ARM64 output in absolute units.

| Sample | Engine | Median ms | ARM64 speedup | Max abs. error | Abs. checksum error |
|---|---|---:|---:|---:|---:|
| mroz | arm64 | 0.01438 | 1.00× | 0.000e+00 | 0.000e+00 |
| mroz | clang | 0.01960 | 1.36× | 3.908e-14 | 3.331e-16 |
| mroz | numpy | 0.11433 | 7.95× | 1.094e-12 | 8.882e-16 |
| mroz | R | 3.45182 | 240.13× | 8.203e-12 | 8.771e-15 |
| sipp | arm64 | 0.10983 | 1.00× | 0.000e+00 | 0.000e+00 |
| sipp | clang | 0.15421 | 1.40× | 2.183e-11 | 5.107e-15 |
| sipp | numpy | 0.51313 | 4.67× | 5.093e-11 | 9.392e-14 |
| sipp | R | 22.32814 | 203.29× | 7.276e-12 | 1.708e-13 |
| ff49 | arm64 | 4.70512 | 1.00× | 0.000e+00 | 0.000e+00 |
| ff49 | clang | 6.14959 | 1.31× | 8.527e-14 | 0.000e+00 |
| ff49 | numpy | 18.05688 | 3.84× | 8.100e-13 | 2.132e-13 |
| ff49 | R | 260.06293 | 55.27× | 3.979e-13 | 9.948e-14 |
<!-- measured:end -->

[Measured results](benchmarks/results.json) include every sample time, version, source and packed input hash, output digest and unrounded error. The checksum is the mean over finite output cells. Verification compares every one of 25 scalar slots, all ten fields per benchmark, and all 51 × 51 grids, with matching undefined masks and maximum absolute error ≤ 1e−10. FF49 uses three grids. Each IV workload uses six.

The clock covers calculation on resident columns through the last surface. It excludes preparation, validation, startup and file I/O. BLAS is requested to use one thread. ARM64 and Clang alternate order and read the virtual counter, each using its reported frequency. The C reference uses Apple Clang 21 with `-O3 -mcpu=native`, explicit vector reduction and no fast-math. Python 3.12 runs a NumPy 2.6 matrix reference. R 4.6.2 runs `lm`, `sensemakr` 0.1.6 and `iv.sensemakr` 0.1.0 with additional calculations for Oster, first-stage F and IV bounds. The R time includes model construction. These ratios apply to these implementations and exclude the CLI's QR fit, alternative covariance estimates and bootstrap. Stata was unavailable.

## Run an analysis

From the checkout, use Python 3.12 with [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --python 3.12
uv run python -m silicon data/mroz.csv --y lwage --d educ --z fatheduc \
  --controls exper expersq --se HC3 --grid 21 --limit .2 > mroz-report.json
uv run python -m silicon data/sipp1991_401k.csv --y net_tfa --d p401 --z e401 \
  --controls age inc fsize educ db marr twoearn pira hown --q 1 --kd 2 --ky 1
```

The second command retains the file's dollar units. Divide the outcome by 1,000 for the table units. JSON inputs are arrays of records. Both formats accept gzip. Only selected variables determine complete cases. Missing values, dots, NaNs and infinities in model columns drop rows. Invalid numeric text raises an error. The intercept is automatic. Pivoted QR on centered, scaled controls removes aliases at tolerance 1e−10 and reports their names. Absorbed treatments and instruments raise errors.

```python
from silicon.data import prepare
from silicon.sensitivity import analyze

design = prepare("data/mroz.csv", "lwage", "educ", ["exper", "expersq"], "fatheduc")
report = analyze(design, method="bootstrap", reps=999, seed=42, grid=11)
print(report["bootstrap"], report["iv"]["ar_set"], report["oster"]["roots"])
```

* `--se` accepts classical, HC0–HC3, CRV1–CRV3, HAC and bootstrap. Use `--cluster NAME` for one-way clusters, `--lags L` for Bartlett HAC in input order, and `--reps B --seed S` for pairs resampling. Bootstrap resamples whole clusters when supplied and reports skipped singular draws. Robust SEs describe the original slopes. RV, AR, benchmark and grid identities retain classical geometry.
* `--q` sets the proportional reduction. `--null` sets the test target for contours and Oster δ. `--increase` reverses the bias direction for adjusted estimates. `--kd` and `--ky` scale observed partial R² for informal and formal benchmarks. Use `--group exper expersq` to benchmark a block together. An infeasible treatment bound is flagged. A zero adjusted SE gives a null t-statistic.
* `--grid M --limit R` requests M evenly spaced strengths from zero through R on each axis. Rows measure exposure or instrument strength, columns measure outcome strength. The IV grid models joint exogeneity and exclusion violations through omitted variables associated with Z given X and Y − hD given Z and X. For a specified direct effect γ, `--direct-effect 0.01` applies the IV analysis to Y − 0.01Z while leaving OLS unchanged. The data alone cannot identify the separate contributions. AR sets are lists of intervals with null for infinite endpoints. An empty list means the empty set.
* `--rmax` and `--delta` configure the Oster polynomial. The report includes the approximation, real candidate roots after denominator checks, nearest root and δ for the specified null. A root alone cannot establish proportional selection.

## Native kernel and local verification

Full verification requires macOS arm64, Xcode command-line tools, uv and Rscript. The first run can download missing dependencies, including the two CRAN packages into ignored `build/rlib`. Verification is local only.

```bash
./scripts/verify.sh
uv run python -m silicon data/mroz.csv --y lwage --d educ --z fatheduc \
  --controls exper expersq --pack build/mroz.bin > build/mroz.json
./build/silicon_sensemakr build/mroz.bin build/result.bin
uv run python -c 'from pathlib import Path; from silicon.wire import load_output_bin; print(load_output_bin(Path("build/result.bin"))["rv_q"])'
```

The binary expects finite, well-conditioned inputs, at most 31 controls plus intercept and grids up to 101. It solves normal equations with pivoting. Use the QR report for ill-conditioned problems, all Oster roots, disjoint AR sets and robust inference. The native format stores NaNs for unbounded IV endpoints and clips extreme benchmark inputs. Both paths assume an unweighted linear model with one exposure and at most one excluded instrument. Neither implements complex survey weights, multiway clustering or multiple-instrument estimation.

See the [codebase ledger](docs/CODEBASE_LEDGER.md) for formulas, checks and reproduction. Methods follow [Cinelli and Hazlett (2020)](https://doi.org/10.1111/rssb.12348), [Cinelli and Hazlett (2025)](https://doi.org/10.1093/biomet/asaf004) and [Oster (2019)](https://doi.org/10.1080/07350015.2016.1227711). Code is [MIT licensed](LICENSE). Data retain their original terms.
