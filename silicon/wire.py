"""Little-endian SNMK0001/SNMO0001 interchange."""

import pathlib
import struct
from typing import Any

import numpy as np

MAGIC_IN = b"SNMK0001"
MAGIC_OUT = b"SNMO0001"
IN_HDR_FMT = "<8s5Q9dQ"  # optional AR critical value in first reserved slot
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
        "ar_crit": unpacked[14] or t_crit,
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
        out["grid_iv_est_lo"] = np.frombuffer(raw, dtype="<f8", count=g_n, offset=off).reshape(M_g, M_g).copy()
        off += g_n * 8
        out["grid_iv_est_hi"] = np.frombuffer(raw, dtype="<f8", count=g_n, offset=off).reshape(M_g, M_g).copy()
        off += g_n * 8

    if off != len(raw):
        raise ValueError(f"Output byte length mismatch: expected {off}, got {len(raw)}")
    return out
