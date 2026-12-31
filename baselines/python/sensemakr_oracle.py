"""Exact independent analytical reference oracle for sensemakr-silicon.

Implements:
  - Cinelli & Hazlett (2020 JRSS-B): OLS partial R^2, RV_q, RV_{q,alpha}, extreme
    confounding, informal & formal covariate benchmarking (Theorem 2), and
    sensitivity-adjusted estimate/SE/t contour grids.
  - Cinelli & Hazlett (2025 Biometrika, iv.sensemakr): 2SLS, first-stage F,
    reduced form, Anderson-Rubin sensitivity (AR RV_q, AR RV_{q,alpha}, AR t-grid,
    sensitivity-adjusted 2SLS bounds grid, and exact Anderson-Rubin CI).
  - Oster (2019 JBES): exact cubic identified-set beta*(R_max, delta), delta*, and
    closed-form beta_approx.
"""

from __future__ import annotations

import math
import pathlib
import struct
from typing import Any

import numpy as np

MAGIC_IN = b"SNMK0001"
MAGIC_OUT = b"SNMO0001"
IN_HDR_FMT = "<8s5Q8d2Q"  # 16 + 40 + 64 + 16 = 128 bytes
OUT_HDR_FMT = "<8s9Q21dQ"  # 8 + 72 + 168 + 8? Wait: check exact byte count!
# Let's check: 8 + 9*8 + 21*8 + 1*8 = 8 + 72 + 168 + 8 = 256? No:
# 10 u64s (including magic) = 80 bytes, 25 f64s = 200 bytes, 1 u64 = 8 bytes -> 288 bytes (0x120)
OUT_HDR_FMT = "<8s9Q25dQ"

assert struct.calcsize(IN_HDR_FMT) == 128
assert struct.calcsize(OUT_HDR_FMT) == 288


def load_input_bin(path: pathlib.Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError(f"Input file too small: {len(raw)} bytes")
    unpacked = struct.unpack(IN_HDR_FMT, raw[:128])
    magic = unpacked[0]
    if magic != MAGIC_IN:
        raise ValueError(f"Bad magic: {magic!r}")
    N, K_x, K_b, M_g, has_iv = unpacked[1:6]
    q, t_crit, kd, ky, oster_rmax, oster_delta, tau0, grid_max_r2 = unpacked[6:14]
    expected_bytes = 128 + (2 + has_iv + K_x) * N * 8 + K_b * 8
    if len(raw) != expected_bytes:
        raise ValueError(f"Size mismatch: {len(raw)} != {expected_bytes}")

    off = 128
    y = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += N * 8
    d = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += N * 8
    z_iv = None
    if has_iv:
        z_iv = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
        off += N * 8
    X = np.frombuffer(raw, dtype="<f8", count=K_x * N, offset=off).reshape(K_x, N).copy()
    off += K_x * N * 8
    bench_idx = np.frombuffer(raw, dtype="<u8", count=K_b, offset=off).copy()

    return {
        "N": int(N),
        "K_x": int(K_x),
        "K_b": int(K_b),
        "M_g": int(M_g),
        "has_iv": int(has_iv),
        "q": float(q),
        "t_crit": float(t_crit),
        "kd": float(kd),
        "ky": float(ky),
        "oster_rmax": float(oster_rmax),
        "oster_delta": float(oster_delta),
        "tau0": float(tau0),
        "grid_max_r2": float(grid_max_r2),
        "y": y,
        "d": d,
        "z_iv": z_iv,
        "X": X,  # shape (K_x, N)
        "bench_idx": bench_idx,
    }


def load_output_bin(path: pathlib.Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < 288:
        raise ValueError(f"Output file too small: {len(raw)} bytes")
    u = struct.unpack(OUT_HDR_FMT, raw[:288])
    if u[0] != MAGIC_OUT:
        raise ValueError(f"Bad output magic: {u[0]!r}")
    N, K_x, K_b, M_g, has_iv, dof, ticks_compute, cntfrq, iv_ar_bounded = u[1:10]
    scalars = u[10:35]
    names = [
        "ols_est",
        "ols_se",
        "ols_t",
        "partial_r2",
        "r2_full",
        "r2_short",
        "beta_short",
        "r2_dx",
        "rv_q",
        "rv_qa",
        "extreme_r2dz",
        "oster_rmax_eff",
        "oster_delta_star",
        "oster_beta_star",
        "oster_beta_approx",
        "iv_est",
        "iv_se",
        "iv_fs_f",
        "iv_rf_est",
        "iv_rf_t",
        "iv_rv_q",
        "iv_rv_qa",
        "iv_ar_ci_lo",
        "iv_ar_ci_hi",
        "iv_ext_r2wx",
    ]
    out: dict[str, Any] = {
        "N": int(N),
        "K_x": int(K_x),
        "K_b": int(K_b),
        "M_g": int(M_g),
        "has_iv": int(has_iv),
        "dof": int(dof),
        "ticks_compute": int(ticks_compute),
        "cntfrq": int(cntfrq),
        "ms_compute": (ticks_compute * 1000.0 / cntfrq) if cntfrq else 0.0,
        "iv_ar_bounded": int(iv_ar_bounded),
    }
    for k, v in zip(names, scalars):
        out[k] = float(v)

    off = 288
    bench_arr = np.frombuffer(raw, dtype="<f8", count=K_b * 10, offset=off).reshape(K_b, 10).copy()
    off += K_b * 10 * 8
    out["benchmarks"] = bench_arr

    g_n = M_g * M_g
    out["grid_adj_est"] = np.frombuffer(raw, dtype="<f8", count=g_n, offset=off).reshape(M_g, M_g).copy()
    off += g_n * 8
    out["grid_adj_se"] = np.frombuffer(raw, dtype="<f8", count=g_n, offset=off).reshape(M_g, M_g).copy()
    off += g_n * 8
    out["grid_adj_t"] = np.frombuffer(raw, dtype="<f8", count=g_n, offset=off).reshape(M_g, M_g).copy()
    off += g_n * 8

    if has_iv:
        out["grid_iv_ar_t"] = np.frombuffer(raw, dtype="<f8", count=g_n, offset=off).reshape(M_g, M_g).copy()
        off += g_n * 8
        out["grid_iv_est_lo"] = (
            np.frombuffer(raw, dtype="<f8", count=g_n, offset=off).reshape(M_g, M_g).copy()
        )
        off += g_n * 8
        out["grid_iv_est_hi"] = (
            np.frombuffer(raw, dtype="<f8", count=g_n, offset=off).reshape(M_g, M_g).copy()
        )
        off += g_n * 8

    if off != len(raw):
        raise ValueError(f"Output byte length mismatch: expected {off}, got {len(raw)}")
    return out


def _rv_from_f(f_val: float) -> float:
    if f_val <= 0.0:
        return 0.0
    f2 = f_val * f_val
    return 0.5 * (math.sqrt(f2 * f2 + 4.0 * f2) - f2)


def _solve_oster_cubic(
    sigma_y2: float,
    sigma_d2: float,
    tau_x: float,
    delta_beta: float,
    delta_r: float,
    delta_max: float,
    delta: float,
) -> float:
    """Solve Oster (2019 JBES) Proposition 1 exact equation for b = beta_hat - beta*."""
    c3 = (delta - 1.0) * tau_x * (sigma_d2 - tau_x)
    c2 = (delta - 2.0) * tau_x * sigma_d2 * delta_beta
    c1 = delta * (sigma_d2 - tau_x) * sigma_y2 * delta_max - tau_x * (
        sigma_y2 * delta_r + sigma_d2 * delta_beta * delta_beta
    )
    c0 = delta * sigma_d2 * delta_beta * sigma_y2 * delta_max

    scale = abs(c2) + abs(c1) + abs(c0) + 1.0
    if abs(c3) <= 1e-14 * scale:
        # Quadratic (includes exact delta == 1.0 case)
        if abs(c2) <= 1e-14 * (abs(c1) + abs(c0) + 1.0):
            return -c0 / c1 if abs(c1) > 0.0 else 0.0
        disc = c1 * c1 - 4.0 * c2 * c0
        if disc < 0.0:
            return 0.0
        sd = math.sqrt(disc)
        r1 = (-c1 - sd) / (2.0 * c2)
        r2 = (-c1 + sd) / (2.0 * c2)
        return r1 if abs(r1) <= abs(r2) else r2

    # Full cubic: use numpy.roots on exact coefficients and pick real root closest to 0
    roots = np.roots([c3, c2, c1, c0])
    real_roots = [float(r.real) for r in roots if abs(r.imag) <= 1e-9 * (1.0 + abs(r.real))]
    if not real_roots:
        return 0.0
    return min(real_roots, key=abs)


def run_oracle(inp: dict[str, Any]) -> dict[str, Any]:
    N = inp["N"]
    K_x = inp["K_x"]
    K_b = inp["K_b"]
    M_g = inp["M_g"]
    has_iv = inp["has_iv"]
    q = inp["q"]
    t_crit = inp["t_crit"]
    kd = inp["kd"]
    ky = inp["ky"]
    oster_rmax = inp["oster_rmax"]
    oster_delta = inp["oster_delta"]
    tau0 = inp["tau0"]
    grid_max_r2 = inp["grid_max_r2"]

    y = inp["y"]
    d = inp["d"]
    X = inp["X"].T  # (N, K_x)
    dof = N - K_x - 1
    dof_d = N - K_x

    # 1. Short regression Y ~ 1 + D
    ym = y - np.mean(y)
    dm = d - np.mean(d)
    tss_y = float(np.dot(ym, ym))
    tss_d = float(np.dot(dm, dm))
    cov_yd = float(np.dot(ym, dm))
    beta_short = cov_yd / tss_d
    r2_short = (cov_yd * cov_yd) / (tss_d * tss_y)

    # 2. Full OLS Y ~ D + X
    W = np.column_stack([d, X])  # (N, 1 + K_x)
    WtW = W.T @ W
    WtW_inv = np.linalg.inv(WtW)
    Wty = W.T @ y
    beta_ols = WtW_inv @ Wty
    rss_ols = float(np.dot(y, y) - np.dot(beta_ols, Wty))
    ols_est = float(beta_ols[0])
    ols_se = math.sqrt((rss_ols / dof) * float(WtW_inv[0, 0]))
    ols_t = ols_est / ols_se
    partial_r2 = (ols_t * ols_t) / (ols_t * ols_t + dof)
    r2_full = 1.0 - rss_ols / tss_y

    # 3. Auxiliary regression D ~ X
    XtX = X.T @ X
    XtX_inv = np.linalg.inv(XtX)
    Xtd = X.T @ d
    delta_dx = XtX_inv @ Xtd
    rss_dx = float(np.dot(d, d) - np.dot(delta_dx, Xtd))
    r2_dx = 1.0 - rss_dx / tss_d

    # 4. Cinelli & Hazlett (2020) OLS Sensitivity
    f_val = abs(ols_t) / math.sqrt(dof)
    f_q = q * f_val
    f_crit = t_crit / math.sqrt(dof - 1)
    f_qa = f_q - f_crit
    rv_q = _rv_from_f(f_q)
    rv_qa = _rv_from_f(f_qa) if f_qa > 0.0 else 0.0
    extreme_r2dz = (f_q * f_q) / (1.0 + f_q * f_q)

    # 5. Oster (2019 JBES) Bridge
    rmax_eff = oster_rmax if oster_rmax > 0.0 else min(1.0, 1.3 * r2_full)
    sigma_y2 = tss_y / N
    sigma_d2 = tss_d / N
    tau_x = sigma_d2 * (1.0 - r2_dx)
    delta_beta = beta_short - ols_est
    delta_r = r2_full - r2_short
    delta_max = rmax_eff - r2_full

    oster_beta_approx = ols_est - oster_delta * delta_beta * (delta_max / delta_r)
    b_star = _solve_oster_cubic(sigma_y2, sigma_d2, tau_x, delta_beta, delta_r, delta_max, oster_delta)
    oster_beta_star = ols_est - b_star

    # delta* for beta = tau0 -> b = ols_est - tau0
    b_t = ols_est - tau0
    num_d = b_t * tau_x * (sigma_y2 * delta_r + sigma_d2 * (delta_beta + b_t) ** 2 - b_t * b_t * tau_x)
    den_d = (sigma_d2 * delta_beta + (sigma_d2 - tau_x) * b_t) * (sigma_y2 * delta_max + b_t * b_t * tau_x)
    oster_delta_star = num_d / den_d if abs(den_d) > 0.0 else 0.0

    # 6. Benchmark covariates
    sign_tau = 1.0 if ols_est >= 0.0 else -1.0
    bench_arr = np.zeros((K_b, 10), dtype=np.float64)
    for b_i, col_idx in enumerate(inp["bench_idx"]):
        j = int(col_idx)
        # t_{Y ~ X_j | D, X_{-j}}
        se_yx_j = math.sqrt((rss_ols / dof) * float(WtW_inv[1 + j, 1 + j]))
        t_yx_j = float(beta_ols[1 + j]) / se_yx_j
        r2_yx_j = (t_yx_j * t_yx_j) / (t_yx_j * t_yx_j + dof)
        # t_{D ~ X_j | X_{-j}}
        se_dx_j = math.sqrt((rss_dx / dof_d) * float(XtX_inv[j, j]))
        t_dx_j = float(delta_dx[j]) / se_dx_j
        r2_dx_j = (t_dx_j * t_dx_j) / (t_dx_j * t_dx_j + dof_d)

        # Informal
        inf_r2dz = min(kd * r2_dx_j, 1.0 - 1e-12)
        inf_r2yz = min(ky * r2_yx_j, 1.0)
        inf_bf = math.sqrt(inf_r2yz * inf_r2dz / (1.0 - inf_r2dz))
        inf_bias = ols_se * math.sqrt(dof) * inf_bf
        inf_est = ols_est - sign_tau * inf_bias
        inf_se = ols_se * math.sqrt(dof / (dof - 1)) * math.sqrt((1.0 - inf_r2yz) / (1.0 - inf_r2dz))
        inf_t = (inf_est - tau0) / inf_se if inf_se > 0.0 else 0.0

        # Formal (Cinelli & Hazlett 2020 Theorem 2)
        frm_r2dz = min(kd * r2_dx_j / (1.0 - r2_dx_j), 1.0 - 1e-12)
        b2 = min(kd * r2_dx_j, 1.0 - 1e-12)
        rho_xz_sq = min((r2_dx_j / (1.0 - r2_dx_j)) * (b2 / (1.0 - b2)), 1.0 - 1e-12)
        rho_xz = math.sqrt(rho_xz_sq)
        eta = ((math.sqrt(ky) + rho_xz) / math.sqrt(1.0 - rho_xz_sq)) * math.sqrt(r2_yx_j / (1.0 - r2_yx_j))
        frm_r2yz = min(1.0, eta * eta)
        frm_bf = math.sqrt(frm_r2yz * frm_r2dz / (1.0 - frm_r2dz))
        frm_bias = ols_se * math.sqrt(dof) * frm_bf
        frm_est = ols_est - sign_tau * frm_bias
        frm_se = ols_se * math.sqrt(dof / (dof - 1)) * math.sqrt((1.0 - frm_r2yz) / (1.0 - frm_r2dz))
        frm_t = (frm_est - tau0) / frm_se if frm_se > 0.0 else 0.0

        bench_arr[b_i] = [
            r2_dx_j,
            r2_yx_j,
            inf_r2dz,
            inf_r2yz,
            inf_est,
            inf_t,
            frm_r2dz,
            frm_r2yz,
            frm_est,
            frm_t,
        ]

    # 7. Contour grids
    axis = (
        np.linspace(0.0, grid_max_r2, M_g, dtype=np.float64)
        if M_g > 1
        else np.array([0.0], dtype=np.float64)
    )
    r2d_grid, r2y_grid = np.meshgrid(axis, axis, indexing="ij")
    bf_grid = np.sqrt((r2y_grid * r2d_grid) / (1.0 - r2d_grid))
    grid_adj_est = ols_est - sign_tau * (ols_se * math.sqrt(dof) * bf_grid)
    grid_adj_se = ols_se * math.sqrt(dof / (dof - 1)) * np.sqrt((1.0 - r2y_grid) / (1.0 - r2d_grid))
    grid_adj_t = (grid_adj_est - tau0) / grid_adj_se

    out: dict[str, Any] = {
        "N": N,
        "K_x": K_x,
        "K_b": K_b,
        "M_g": M_g,
        "has_iv": has_iv,
        "dof": dof,
        "ols_est": ols_est,
        "ols_se": ols_se,
        "ols_t": ols_t,
        "partial_r2": partial_r2,
        "r2_full": r2_full,
        "r2_short": r2_short,
        "beta_short": beta_short,
        "r2_dx": r2_dx,
        "rv_q": rv_q,
        "rv_qa": rv_qa,
        "extreme_r2dz": extreme_r2dz,
        "oster_rmax_eff": rmax_eff,
        "oster_delta_star": oster_delta_star,
        "oster_beta_star": oster_beta_star,
        "oster_beta_approx": oster_beta_approx,
        "benchmarks": bench_arr,
        "grid_adj_est": grid_adj_est,
        "grid_adj_se": grid_adj_se,
        "grid_adj_t": grid_adj_t,
    }

    # 8. 2SLS / IV & Anderson-Rubin Sensitivity (Cinelli & Hazlett 2025 Biometrika)
    if has_iv:
        z = inp["z_iv"]
        U = np.column_stack([y, d, z])
        S = U.T @ U - (U.T @ X) @ XtX_inv @ (X.T @ U)
        S_YY, S_YD, S_YW = float(S[0, 0]), float(S[0, 1]), float(S[0, 2])
        S_DD, S_DW = float(S[1, 1]), float(S[1, 2])
        S_WW = float(S[2, 2])

        pi_hat = S_DW / S_WW
        rss_fs = S_DD - pi_hat * pi_hat * S_WW
        se_fs = math.sqrt(rss_fs / (dof * S_WW))
        t_fs = pi_hat / se_fs
        iv_fs_f = t_fs * t_fs

        gamma_hat = S_YW / S_WW
        rss_rf = S_YY - gamma_hat * gamma_hat * S_WW
        se_rf = math.sqrt(rss_rf / (dof * S_WW))
        t_rf = gamma_hat / se_rf

        iv_est = S_YW / S_DW
        rss_iv = S_YY - 2.0 * iv_est * S_YD + iv_est * iv_est * S_DD
        iv_se = math.sqrt(rss_iv / dof) * math.sqrt(S_WW) / abs(S_DW)

        # Anderson-Rubin at tau0
        S_YY_0 = S_YY - 2.0 * tau0 * S_YD + tau0 * tau0 * S_DD
        S_YW_0 = S_YW - tau0 * S_DW
        g0 = S_YW_0 / S_WW
        rss0 = S_YY_0 - g0 * g0 * S_WW
        se0 = math.sqrt(rss0 / (dof * S_WW))
        t_ar0 = g0 / se0

        f_ar = abs(t_ar0) / math.sqrt(dof)
        fq_ar = q * f_ar
        fqa_ar = fq_ar - f_crit
        iv_rv_q = _rv_from_f(fq_ar)
        iv_rv_qa = _rv_from_f(fqa_ar) if fqa_ar > 0.0 else 0.0
        iv_ext_r2wx = (fq_ar * fq_ar) / (1.0 + fq_ar * fq_ar)

        # Exact unconfounded AR CI (using factored half-discriminant, zero cancellation)
        q_num = (S_DW * S_DW / S_WW) * rss_iv
        q_det = S_DD * S_YY - S_YD * S_YD

        c_ci = t_crit / math.sqrt(dof)
        c2 = c_ci * c_ci
        A_ci = (1.0 + c2) * (S_DW * S_DW) / S_WW - c2 * S_DD
        H_ci = (1.0 + c2) * (S_YW * S_DW) / S_WW - c2 * S_YD
        disc_half_ci = c2 * ((1.0 + c2) * q_num - c2 * q_det)
        if A_ci > 0.0 and disc_half_ci >= 0.0:
            sd_ci = math.sqrt(disc_half_ci)
            iv_ar_bounded = 1
            iv_ar_ci_lo = (H_ci - sd_ci) / A_ci
            iv_ar_ci_hi = (H_ci + sd_ci) / A_ci
        else:
            iv_ar_bounded = 0
            iv_ar_ci_lo = float("nan")
            iv_ar_ci_hi = float("nan")

        # IV contour grids
        sign_g0 = 1.0 if g0 >= 0.0 else -1.0
        g0_adj = g0 - sign_g0 * (se0 * math.sqrt(dof) * bf_grid)
        se0_adj = se0 * math.sqrt(dof / (dof - 1)) * np.sqrt((1.0 - r2y_grid) / (1.0 - r2d_grid))
        grid_iv_ar_t = g0_adj / se0_adj

        # 2SLS estimate bounds across (r2w, r2y)
        c2_g = bf_grid * bf_grid
        A_g = (1.0 + c2_g) * (S_DW * S_DW) / S_WW - c2_g * S_DD
        H_g = (1.0 + c2_g) * (S_YW * S_DW) / S_WW - c2_g * S_YD
        disc_half_g = c2_g * ((1.0 + c2_g) * q_num - c2_g * q_det)
        valid = (A_g > 0.0) & (disc_half_g >= 0.0)
        grid_iv_est_lo = np.full((M_g, M_g), np.nan, dtype=np.float64)
        grid_iv_est_hi = np.full((M_g, M_g), np.nan, dtype=np.float64)
        sd_g = np.sqrt(np.where(valid, disc_half_g, 0.0))
        grid_iv_est_lo[valid] = (H_g[valid] - sd_g[valid]) / A_g[valid]
        grid_iv_est_hi[valid] = (H_g[valid] + sd_g[valid]) / A_g[valid]

        out.update(
            {
                "iv_est": iv_est,
                "iv_se": iv_se,
                "iv_fs_f": iv_fs_f,
                "iv_rf_est": gamma_hat,
                "iv_rf_t": t_rf,
                "iv_rv_q": iv_rv_q,
                "iv_rv_qa": iv_rv_qa,
                "iv_ar_bounded": iv_ar_bounded,
                "iv_ar_ci_lo": iv_ar_ci_lo,
                "iv_ar_ci_hi": iv_ar_ci_hi,
                "iv_ext_r2wx": iv_ext_r2wx,
                "grid_iv_ar_t": grid_iv_ar_t,
                "grid_iv_est_lo": grid_iv_est_lo,
                "grid_iv_est_hi": grid_iv_est_hi,
            }
        )
    else:
        out.update(
            {
                "iv_est": 0.0,
                "iv_se": 0.0,
                "iv_fs_f": 0.0,
                "iv_rf_est": 0.0,
                "iv_rf_t": 0.0,
                "iv_rv_q": 0.0,
                "iv_rv_qa": 0.0,
                "iv_ar_bounded": 0,
                "iv_ar_ci_lo": 0.0,
                "iv_ar_ci_hi": 0.0,
                "iv_ext_r2wx": 0.0,
            }
        )
    return out
