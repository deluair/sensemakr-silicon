# sensemakr-silicon

Raw Apple Silicon ARM64 + 128-bit NEON Mach-O kernel for omitted-variable bias (OVB), instrumental-variables (`iv.sensemakr`), and coefficient-stability (Oster 2019) sensitivity analysis — emitted directly from Python stdlib with zero compiler, zero assembler, zero linker, zero `libc`, and zero `libm`.

## What It Implements

- **OLS & Sufficient Statistics (`Cinelli & Hazlett 2020`, JRSS-B):**
  - 4x2-wide 128-bit NEON FP64 (`fmla.2d`) symmetric Gram accumulation and centered moments (`Y ~ D + X`, `D ~ X`, and short regression `Y ~ D`).
  - Partial $R^2$ (`partial_r2`), Robustness Values ($RV_q$ and $RV_{q,\alpha}$), and extreme-confounding thresholds ($R^2_{Y\sim Z|X,D} = 1$).
  - Informal and formal covariate benchmarking ($k_D, k_Y$ bounds via Cinelli & Hazlett 2020 Theorem 2).
  - 2-wide NEON FP64 contour grids for sensitivity-adjusted estimates, standard errors, and $t$-statistics over $(R^2_{D\sim Z|X}, R^2_{Y\sim Z|X,D})$.
- **2SLS / IV & Anderson-Rubin Sensitivity (`Cinelli & Hazlett 2025`, Biometrika / `iv.sensemakr`):**
  - First-stage $F$, reduced-form estimate and $t$-statistic, and 2SLS point estimate & standard error via $3\times 3$ Schur complement.
  - Simultaneous instrument exogeneity + exclusion-restriction sensitivity: Anderson-Rubin $RV_q^{\text{IV}}$, $RV_{q,\alpha}^{\text{IV}}$, extreme confounding $R^2_{W\sim U|X}$, exact unconfounded AR $(1-\alpha)$ confidence interval, and 2-wide NEON contour grids for adjusted AR $t$-statistics and sensitivity-adjusted 2SLS estimate bounds $[\hat{\tau}_{\text{low}}, \hat{\tau}_{\text{high}}]$.
- **Coefficient-Stability Bridge (`Oster 2019`, JBES):**
  - Closed-form $\beta^*_{\text{approx}}(R_{\max}, \delta)$, exact $\delta^*$ for $\beta = \tau_0$, and exact cubic root selection $\beta^*(R_{\max}, \delta)$ using derivative-bracketed bisection (zero `libm`).
- **Apple Silicon Native Binary Hygiene:**
  - `build/silicon_sensemakr`: **16,638 bytes (16.25 KiB)**, `1,904` instructions (`97` NEON SIMD instructions, `movi.2d` zeroing, zero `eor.16b`, zero register-31 `xzr` bugs).
  - Direct XNU `svc #0x80` syscalls (`open`, `lseek`, `mmap`, `write`, `close`, `munmap`, `exit`), hardware `CNTVCT_EL0` / `CNTFRQ_EL0` cycle timing, empty `nm -u`, valid ad-hoc SHA-256 `codesign`.

## Measured Parity & Benchmarks (Apple M5)

Measured locally via `benchmarks/run_benchmarks.py` (`benchmarks/results.json`):

| Workload | Raw ARM64+NEON (`build/silicon_sensemakr`) | C `-O3 -mcpu=native` (`build/c_sensemakr`) | Python (`NumPy`) | Speedup vs Python | Speedup vs C `-O3` |
|---|---:|---:|---:|---:|---:|
| Baseline 10k ($N=10{,}000, K_x=8, M_g=21$, IV+Oster) | **3.046 ms** (0.098 ms compute) | 2.841 ms (0.353 ms compute) | 41.013 ms | **13.47x** | **0.93x** (3.59x compute) |
| Scale 500k ($N=500{,}000, K_x=12, M_g=51$, IV+Oster) | **16.454 ms** (8.946 ms compute) | 37.503 ms (31.909 ms compute) | 81.553 ms | **4.96x** | **2.28x** (3.57x compute) |

- **Peak RSS (500k):** `58.77 MiB` (`silicon_sensemakr`) vs `162.70 MiB` (`python`)
- **Numerical Parity (Class A vs Python & C):** `max_abs_diff = 3.638e-12`, `max_rel_diff = 6.156e-13`

## Usage & Local Verification

```bash
./scripts/verify.sh
```

```bash
python3 silicon/kernel_sensemakr.py
./build/silicon_sensemakr data/sensemakr_ols_iv_10k.bin /tmp/out.bin
```

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen.
