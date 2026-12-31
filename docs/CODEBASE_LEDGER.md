# Codebase ledger

## Scope and audit

The original checkout used a Python emitter, a C comparison and a NumPy oracle. It contained no Cargo workspace. Its performance report labeled every host M5, timed Python fewer times than native executables, generated both workloads, and checked only the small ARM64 result against NumPy. Missing reference values were skipped without comparing masks. A fresh checkout lacked the ignored binary fixtures required by the first verification step.

The current [receipt](../benchmarks/results.json) is the source for [README](../README.md) tables. The [manifest](../data/MANIFEST.md) covers real inputs. Synthetic data remain only in deterministic tests. No hosted workflow is needed.

## Components and contracts

| Path | Responsibility | Key check |
|---|---|---|
| `silicon/data.py`, `__main__.py` | Named CSV/JSON input, complete cases, intercept, rank selection, strict JSON output and optional native export | Pivot only centered and normalized nuisance columns. Reject absorbed focal variables and report aliases. |
| `silicon/sensitivity.py` | QR residualization, formal and informal benchmarks, OLS and AR contours, IV and Oster sets | Compare fitted slopes with empirical binary results, invert the AR quadratic and check Oster roots against implied δ. |
| `silicon/inference.py` | OLS and IV sampling uncertainty | Compare to statsmodels, linearmodels and dense cluster calculations. |
| `silicon/wire.py` | Binary readers and struct formats | Verify magic, byte lengths, grid shape and IV fields. |
| `silicon/kernel_sensemakr.py`, `arm64.py`, `macho.py`, `runtime_helpers.py` | Machine code, instructions, code signature and XNU I/O | Re-emit and compare bytes, disassemble, inspect undefined symbols and validate signature. |
| `baselines/c/sensemakr.c` | Same mapped input, output layout, Gram solve and timing boundary | Compile with native optimization and vectorized 1,024-element block reductions. |
| `baselines/python/sensemakr_oracle.py` | NumPy matrix reference with independent polynomial roots for cubic cases | Match every statistic, benchmark and grid cell. |
| `baselines/r/benchmark.R` | CRAN sensitivity calls, QR fits and derived statistics for the published settings | Use residual cross-products for the large first-stage F, avoiding precision loss from squaring a rounded t. |
| `benchmarks/workloads.py`, `run_benchmarks.py`, `report.py` | Construct the three designs, time and verify four engines, render tables | Hash inputs, check nine samples, recompute medians and ratios and compare fresh numerical results to the committed receipt. |
| `scripts/verify.sh`, `scripts/ensure_r.R`, `tests/` | Local verification and dependency setup | Reject hosted workflows, runner debris, private paths, malformed inputs and numerical drift. |

## Statistical conventions

With residual degrees of freedom ν, let f = q |t| / √ν and c = t(1 − α/2, ν − 1) / √(ν − 1). For x > 0 the equal-strength solution is 2 / (1 + √(1 + 4/x²)). The point RV uses x = f. The significance RV is zero for f ≤ c, uses (f² − c²)/(1 + f²) when fc > 1 and f > c, and uses x = f − c otherwise. At strengths (u,v), the adverse bias magnitude is SE × √(νuv/(1 − u)). Standard errors scale by √[ν(1 − v)/((ν − 1)(1 − u))].

Benchmarks compare each retained control with the exposure conditional on other controls and with the outcome conditional on exposure and other controls. Group strengths use reductions in residual sums of squares from adding a block. Informal scenarios scale the two observed partial R² values. Formal scenarios use the odds and induced-correlation formulas from [sensemakr](https://carloscinelli.com/sensemakr/). An IV benchmark uses Z and Y − hD. A specified direct effect γ replaces Y by Y − γZ for IV calculations, leaving the original OLS fit intact.

For first-stage slope π and reduced form g, the IV target is h = (1 − q)g/π. As in [iv.sensemakr](https://carloscinelli.com/iv.sensemakr/articles/iv.sensemakr.html), report the smaller RV of the AR target and first stage. The user-specified null is independent of q. Unadjusted AR inference uses ν degrees of freedom. The QR path inverts (g − hπ)² ≤ k² Var(g − hπ) for bounded, disconnected, half-line, empty and full sets. Grid estimate sets take k equal to the bias factor times √ν. Grid confidence sets maximize the adjusted threshold over outcome strength up to v. A zero first stage still permits AR inference.

Oster uses the intercept-only short controls and the full observed controls. The CLI standardizes the bias polynomial by the outcome-to-treatment SD ratio, returns real candidates after observed-index and denominator checks, and reports the nearest solution separately. Near multiple roots can be sensitive to rounding. The native solver brackets the cubic by derivative intervals, uses a rationalized quadratic formula and reports one root. No incremental fit yields undefined bridge statistics.

For residualized treatment d, residualized instrument z and structural residual e, the score for the focal coefficient is zᵢeᵢ/(z′d). OLS uses z = d. HC1 scales variance by n/ν. CRV1 uses G/(G − 1) × (n − 1)/ν. With H the possibly asymmetric IV fitted-value map, CRV2 whitens each cluster block of (I − H)(I − H)′ under the iid working model. CRV3 solves with I − Hgg and multiplies variance by (G − 1)/G about the full estimate. HC2 and HC3 use corresponding row corrections without cluster multipliers. Cluster corrections operate in the span of the two low-rank factors. HAC uses Bartlett weights 1 − j/(L + 1) without small-sample scaling. Bootstrap refits each draw, reports the number skipped and returns percentile intervals. These sampling options do not replace classical t statistics in the sensitivity algebra.

## Native execution and measurement

The 128-byte little-endian SNMK0001 header precedes Y, D, optional Z, the control columns including intercept and zero-based benchmark indices. Byte offset 112 stores a separate AR critical value. Legacy zero uses the original common cutoff. SNMO0001 starts with 288 bytes, followed by ten doubles per benchmark and row-major grids. See `silicon/wire.py` for the exact order.

The old kernel scanned scalars for finiteness, reread both vectors for every Gram entry, and repeated square roots across grids. The new finite check reduces absolute maxima with NaN propagation. The Gram loop uses paired loads and 16 register accumulators for four concurrent dots. Tail paths cover single columns, pairs and odd observations. The grid loops cache common square roots in retired inversion workspace. The hot dot loop has no stack traffic. Small matrix inversions still use partial-pivot Gauss–Jordan elimination, so ill-conditioned designs belong on the QR path.

Both native binaries read CNTVCT_EL0 and convert ticks using their own CNTFRQ_EL0. On this host the reported frequencies differ and are stored with each workload. Python uses perf_counter_ns and R uses Sys.time. Timings include each implementation's own allocation and result construction within the calculation boundary. Native output serialization, import, parsing and process launch are outside. The R adapter targets the published settings only. Unbounded endpoints and zero-SE benchmark tests are compared as undefined. The output digest covers 25 doubles and the arrays, excluding volatile counters. Exact byte hashes may differ across engines even with numerical agreement.

## Reproduction

Run from the repository root on Apple Silicon with Python 3.12, uv, R and the Apple command-line tools installed.

```bash
./scripts/verify.sh
# To replace the timing receipt intentionally
uv run --locked --python 3.12 python benchmarks/run_benchmarks.py
uv run --locked --python 3.12 python benchmarks/report.py --write
./scripts/verify.sh
```

Verification writes a fresh temporary receipt and preserves the committed measurements. Timing variation is expected. The local gate checks parity and reproduction without imposing speed ratios on other machines.
