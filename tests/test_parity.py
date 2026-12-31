"""Class A numerical parity, mathematical identity, and malformed/singular input tests."""

from __future__ import annotations

import math
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.sensemakr_oracle import (
    IN_HDR_FMT,
    MAGIC_IN,
    load_input_bin,
    load_output_bin,
    run_oracle,
)

ARM_BIN = ROOT / "build" / "silicon_sensemakr"
C_BIN = ROOT / "build" / "c_sensemakr"
FIXTURE_10K = ROOT / "data" / "sensemakr_ols_iv_10k.bin"
FIXTURE_EDGE = ROOT / "data" / "sensemakr_edge_ols.bin"

SCALAR_KEYS = [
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


def _run_bin(exe: pathlib.Path, in_path: pathlib.Path) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_p = pathlib.Path(tf.name)
    try:
        subprocess.run([str(exe), str(in_path), str(out_p)], check=True, capture_output=True, text=True)
        return load_output_bin(out_p)
    finally:
        out_p.unlink(missing_ok=True)


def _run_expect_fail(exe: pathlib.Path, raw_bytes: bytes) -> int:
    with (
        tempfile.NamedTemporaryFile(suffix=".in.bin", delete=False) as fin,
        tempfile.NamedTemporaryFile(suffix=".out.bin", delete=False) as fout,
    ):
        in_p = pathlib.Path(fin.name)
        out_p = pathlib.Path(fout.name)
    try:
        in_p.write_bytes(raw_bytes)
        proc = subprocess.run([str(exe), str(in_p), str(out_p)], capture_output=True, text=True)
        return proc.returncode
    finally:
        in_p.unlink(missing_ok=True)
        out_p.unlink(missing_ok=True)


def _assert_parity(got: dict, ref: dict, label: str) -> None:
    assert got["N"] == ref["N"] and got["K_x"] == ref["K_x"] and got["dof"] == ref["dof"]
    assert got["iv_ar_bounded"] == ref["iv_ar_bounded"], f"{label} iv_ar_bounded mismatch"

    for k in SCALAR_KEYS:
        gv = float(got[k])
        rv = float(ref[k])
        if math.isnan(rv):
            assert math.isnan(gv), f"{label} {k} expected NaN, got {gv}"
            continue
        abs_diff = abs(gv - rv)
        rel_diff = abs_diff / max(abs(rv), 1e-12)
        assert abs_diff < 1e-10 and rel_diff < 1e-11, (
            f"{label} {k} drift: got={gv:.15f} ref={rv:.15f} abs={abs_diff:.3e} rel={rel_diff:.3e}"
        )

    array_keys = ["benchmarks", "grid_adj_est", "grid_adj_se", "grid_adj_t"]
    if ref["has_iv"]:
        array_keys.extend(["grid_iv_ar_t", "grid_iv_est_lo", "grid_iv_est_hi"])

    for k in array_keys:
        ga = got[k]
        ra = ref[k]
        assert ga.shape == ra.shape, f"{label} {k} shape mismatch"
        assert np.array_equal(np.isnan(ga), np.isnan(ra)), f"{label} {k} NaN mask mismatch"
        valid = ~np.isnan(ra)
        if np.any(valid):
            diff = np.abs(ga[valid] - ra[valid])
            max_abs = float(np.max(diff))
            max_rel = float(np.max(diff / np.maximum(np.abs(ra[valid]), 1e-12)))
            assert max_abs < 1e-10 and max_rel < 1e-11, (
                f"{label} {k} array drift: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}"
            )


@pytest.mark.parametrize("fixture", [FIXTURE_10K, FIXTURE_EDGE], ids=["ols_iv_10k", "edge_ols"])
def test_class_a_parity_silicon_c_python(fixture: pathlib.Path) -> None:
    inp = load_input_bin(fixture)
    py_out = run_oracle(inp)
    c_out = _run_bin(C_BIN, fixture)
    si_out = _run_bin(ARM_BIN, fixture)

    _assert_parity(c_out, py_out, f"C vs Python ({fixture.name})")
    _assert_parity(si_out, py_out, f"Silicon vs Python ({fixture.name})")
    _assert_parity(si_out, c_out, f"Silicon vs C ({fixture.name})")

    # Exact Cinelli & Hazlett (2020) analytical identities
    assert 0.0 <= si_out["rv_qa"] <= si_out["rv_q"] < 1.0
    if inp["q"] == 1.0:
        assert abs(si_out["extreme_r2dz"] - si_out["partial_r2"]) < 1e-13
    if inp["has_iv"]:
        assert si_out["iv_ar_ci_lo"] < si_out["iv_est"] < si_out["iv_ar_ci_hi"]
        assert abs(si_out["grid_iv_est_lo"][0, 0] - si_out["iv_est"]) < 1e-12
        assert abs(si_out["grid_iv_est_hi"][0, 0] - si_out["iv_est"]) < 1e-12
    assert si_out["ticks_compute"] > 0 and si_out["cntfrq"] > 0


def test_oster_three_real_roots_cubic_branch() -> None:
    """Exercise full 3-interval cubic root finder (f1 > 0, f2 < 0, root in [r1, r2]) across all 3 engines."""
    rng = np.random.default_rng(2)
    N, K_x, K_b, M_g = 300, 3, 1, 5
    X = np.ones((K_x, N), dtype=np.float64)
    X[1] = rng.normal(0.0, 1.0, size=N)
    X[2] = rng.normal(0.0, 1.0, size=N)
    u = rng.normal(0.0, 1.0, size=N)
    d = 0.6 * X[1] + 0.4 * X[2] + 0.7 * u + rng.normal(0.0, 0.5, size=N)
    y = 0.9 * d + 0.8 * X[1] - 0.5 * X[2] + 0.9 * u + rng.normal(0.0, 0.6, size=N)

    hdr = struct.pack(IN_HDR_FMT, MAGIC_IN, N, K_x, K_b, M_g, 0, 1.0, 1.97, 1.0, 1.0, 0.80, 2.5, 0.0, 0.4, 0, 0)
    payload = hdr + y.tobytes() + d.tobytes() + X.tobytes() + np.array([1], dtype="<u8").tobytes()
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        p = pathlib.Path(tf.name)
    try:
        p.write_bytes(payload)
        py_out = run_oracle(load_input_bin(p))
        c_out = _run_bin(C_BIN, p)
        si_out = _run_bin(ARM_BIN, p)
        _assert_parity(si_out, py_out, "Silicon vs Python (Oster 3-root cubic)")
        _assert_parity(si_out, c_out, "Silicon vs C (Oster 3-root cubic)")
    finally:
        p.unlink(missing_ok=True)


def test_weak_iv_unbounded_ar_ci() -> None:
    """Verify Class A parity when weak instrument yields an unbounded Anderson-Rubin CI (iv_ar_bounded == 0)."""
    rng = np.random.default_rng(42)
    N, K_x, K_b, M_g = 200, 3, 1, 5
    X = np.ones((K_x, N), dtype=np.float64)
    X[1] = rng.normal(0.0, 1.0, size=N)
    X[2] = rng.normal(0.0, 1.0, size=N)
    z = rng.normal(0.0, 1.0, size=N)
    # Weak first stage (pi = 0.03 -> first-stage F < 1) -> A_ci <= 0 -> unbounded AR CI
    d = 0.03 * z + 0.4 * X[1] - 0.3 * X[2] + rng.normal(0.0, 1.0, size=N)
    y = 1.5 * d + 0.5 * X[1] + 0.2 * X[2] + rng.normal(0.0, 1.0, size=N)

    hdr = struct.pack(IN_HDR_FMT, MAGIC_IN, N, K_x, K_b, M_g, 1, 1.0, 1.972, 1.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0, 0)
    payload = hdr + y.tobytes() + d.tobytes() + z.tobytes() + X.tobytes() + np.array([1], dtype="<u8").tobytes()
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        p = pathlib.Path(tf.name)
    try:
        p.write_bytes(payload)
        py_out = run_oracle(load_input_bin(p))
        c_out = _run_bin(C_BIN, p)
        si_out = _run_bin(ARM_BIN, p)
        assert py_out["iv_ar_bounded"] == 0
        assert si_out["iv_ar_bounded"] == 0
        assert c_out["iv_ar_bounded"] == 0
        _assert_parity(si_out, py_out, "Silicon vs Python (weak-IV unbounded AR)")
        _assert_parity(si_out, c_out, "Silicon vs C (weak-IV unbounded AR)")
    finally:
        p.unlink(missing_ok=True)


def _pack_custom(
    *,
    magic: bytes = MAGIC_IN,
    N: int = 20,
    K_x: int = 2,
    K_b: int = 1,
    M_g: int = 3,
    has_iv: int = 0,
    q: float = 1.0,
    t_crit: float = 2.0,
    y: np.ndarray | None = None,
    d: np.ndarray | None = None,
    z: np.ndarray | None = None,
    X: np.ndarray | None = None,
    bench_idx: list[int] | None = None,
) -> bytes:
    rng = np.random.default_rng(123)
    y_arr = y if y is not None else rng.normal(0.0, 1.0, size=N)
    d_arr = d if d is not None else rng.normal(0.0, 1.0, size=N)
    X_arr = X if X is not None else np.vstack([np.ones(N), rng.normal(0.0, 1.0, size=N)])
    b_arr = np.array(bench_idx if bench_idx is not None else [1], dtype="<u8")
    hdr = struct.pack(IN_HDR_FMT, magic, N, K_x, K_b, M_g, has_iv, q, t_crit, 1.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0, 0)
    parts = [hdr, y_arr.astype("<f8").tobytes(), d_arr.astype("<f8").tobytes()]
    if has_iv:
        z_arr = z if z is not None else rng.normal(0.0, 1.0, size=N)
        parts.append(z_arr.astype("<f8").tobytes())
    parts.append(X_arr.astype("<f8").tobytes())
    parts.append(b_arr.tobytes())
    return b"".join(parts)


@pytest.mark.parametrize("exe", [ARM_BIN, C_BIN], ids=["silicon", "c"])
def test_malformed_and_singular_guards(exe: pathlib.Path) -> None:
    # Missing CLI arguments
    assert subprocess.run([str(exe)], capture_output=True).returncode == 1
    # Missing input file
    miss = subprocess.run([str(exe), "/nonexistent_input_xyz.bin", "/tmp/out.bin"], capture_output=True)
    assert miss.returncode == 2
    # Truncated header
    assert _run_expect_fail(exe, b"SNMK") == 2
    # Bad magic
    assert _run_expect_fail(exe, _pack_custom(magic=b"BADMAGIC")) == 4
    # Truncated payload / trailing garbage
    good = _pack_custom()
    assert _run_expect_fail(exe, good[:-8]) == 3
    assert _run_expect_fail(exe, good + b"\x00" * 8) == 3
    # Zero / insufficient DoF (N <= K_x + 2 -> dof <= 1)
    assert _run_expect_fail(exe, _pack_custom(N=4, K_x=2)) == 3
    # Invalid K_x, M_g, q, bench_idx
    assert _run_expect_fail(exe, _pack_custom(K_x=0, K_b=0, X=np.empty((0, 20)), bench_idx=[])) == 3
    assert _run_expect_fail(exe, _pack_custom(M_g=0)) == 3
    assert _run_expect_fail(exe, _pack_custom(q=0.0)) == 3
    assert _run_expect_fail(exe, _pack_custom(bench_idx=[2])) == 3
    # NaN in Y
    y_nan = np.ones(20, dtype=np.float64)
    y_nan[7] = float("nan")
    assert _run_expect_fail(exe, _pack_custom(y=y_nan)) == 3
    # Constant Y (zero TSS)
    assert _run_expect_fail(exe, _pack_custom(y=np.full(20, 3.0))) == 5
    # Singular X (duplicate column)
    X_dup = np.ones((2, 20), dtype=np.float64)
    assert _run_expect_fail(exe, _pack_custom(X=X_dup)) == 6
    # Irrelevant IV (zero instrument variation or orthogonal to D)
    assert _run_expect_fail(exe, _pack_custom(has_iv=1, z=np.ones(20))) == 6


@pytest.mark.parametrize("exe", [ARM_BIN, C_BIN])
def test_input_extremes_and_unidentified_oster(exe, tmp_path):
    payload = bytearray(_pack_custom())
    for offset in (8, 16, 24, 32, 40):
        corrupt = payload.copy()
        struct.pack_into("<Q", corrupt, offset, 2**64 - 1)
        assert _run_expect_fail(exe, corrupt) == 3
    for offset in (112, 128, 136, 128 + 79 * 8):
        corrupt = payload.copy()
        struct.pack_into("<d", corrupt, offset, -math.inf)
        assert _run_expect_fail(exe, corrupt) == 3
    p = tmp_path / "intercept.bin"
    p.write_bytes(_pack_custom(N=13, K_x=1, K_b=0, M_g=1, X=np.ones((1, 13)), bench_idx=[]))
    got = _run_bin(exe, p)
    _assert_parity(got, run_oracle(load_input_bin(p)), exe.name)
    for key in ("oster_beta_star", "oster_beta_approx", "oster_delta_star"):
        assert math.isnan(got[key])
