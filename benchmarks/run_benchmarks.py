"""3-way benchmark & parity receipt generator for sensemakr-silicon.

Compares:
  1. raw_arm64 (build/silicon_sensemakr)
  2. c_o3      (build/c_sensemakr, clang -O3 -mcpu=native -lm)
  3. python    (baselines/python/bench_sensemakr.py, NumPy + SciPy)

Writes canonical benchmarks/results.json matching catalog schema.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.sensemakr_oracle import load_input_bin, load_output_bin, run_oracle
from data.build_dataset import pack_dataset

SILICON_BIN = ROOT / "build" / "silicon_sensemakr"
C_BIN = ROOT / "build" / "c_sensemakr"
PY_BENCH = ROOT / "baselines" / "python" / "bench_sensemakr.py"
BASELINE_10K = ROOT / "data" / "sensemakr_ols_iv_10k.bin"
OUTPUT_JSON = ROOT / "benchmarks" / "results.json"

MAXRSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)


def measure_silicon_metadata() -> dict[str, Any]:
    dis = subprocess.check_output(["otool", "-tvj", str(SILICON_BIN)], text=True)
    insn_lines = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    neon_lines = [ln for ln in insn_lines if re.search(r"\.(2d|4s|16b|8h|4h|2s)\b", ln)]
    size_bytes = SILICON_BIN.stat().st_size
    return {
        "binary_bytes": size_bytes,
        "binary_kib": round(size_bytes / 1024.0, 2),
        "instructions": len(insn_lines),
        "neon_instructions": len(neon_lines),
    }


def run_timed(cmd: list[str], warmup: int, repeats: int) -> dict[str, Any]:
    for _ in range(warmup):
        subprocess.run(cmd, check=True, capture_output=True)

    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        subprocess.run(cmd, check=True, capture_output=True)
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)

    rss_res = subprocess.run(["/usr/bin/time", "-l", *cmd], check=True, capture_output=True, text=True)
    m = MAXRSS_RE.search(rss_res.stderr)
    if not m:
        raise RuntimeError(f"Failed to parse maxrss from /usr/bin/time -l:\n{rss_res.stderr}")
    maxrss_bytes = int(m.group(1))
    return {
        "median_ms": round(statistics.median(times_ms), 4),
        "min_ms": round(min(times_ms), 4),
        "max_ms": round(max(times_ms), 4),
        "peak_rss_mib": round(maxrss_bytes / (1024.0 * 1024.0), 3),
    }


def run_native_compute_stats(exe: pathlib.Path, in_path: pathlib.Path, repeats: int) -> float:
    vals: list[float] = []
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_p = pathlib.Path(tf.name)
    try:
        for _ in range(repeats):
            subprocess.run([str(exe), str(in_path), str(out_p)], check=True, capture_output=True)
            vals.append(load_output_bin(out_p)["ms_compute"])
        return round(statistics.median(vals), 4)
    finally:
        out_p.unlink(missing_ok=True)


def compute_parity_summary(in_path: pathlib.Path) -> tuple[float, float]:
    py_out = run_oracle(load_input_bin(in_path))
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_p = pathlib.Path(tf.name)
    try:
        subprocess.run([str(SILICON_BIN), str(in_path), str(out_p)], check=True, capture_output=True)
        si_out = load_output_bin(out_p)
    finally:
        out_p.unlink(missing_ok=True)

    max_abs = 0.0
    max_rel = 0.0
    for k, v in py_out.items():
        if k in ("ticks_compute", "cntfrq", "ms_compute"):
            continue
        if isinstance(v, np.ndarray):
            valid = ~np.isnan(v)
            if np.any(valid):
                diff = np.abs(si_out[k][valid] - v[valid])
                max_abs = max(max_abs, float(np.max(diff)))
                max_rel = max(max_rel, float(np.max(diff / np.maximum(np.abs(v[valid]), 1e-12))))
        else:
            sv = float(si_out[k])
            fv = float(v)
            if not np.isnan(fv):
                d = abs(sv - fv)
                max_abs = max(max_abs, d)
                max_rel = max(max_rel, d / max(abs(fv), 1e-12))
    return max_abs, max_rel


def benchmark_workload(in_path: pathlib.Path, warmup: int, repeats: int) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_p = pathlib.Path(tf.name)
    try:
        raw_res = run_timed([str(SILICON_BIN), str(in_path), str(out_p)], warmup=warmup, repeats=repeats)
        raw_res["compute_ms_median"] = run_native_compute_stats(SILICON_BIN, in_path, repeats=repeats)

        c_res = run_timed([str(C_BIN), str(in_path), str(out_p)], warmup=warmup, repeats=repeats)
        c_res["compute_ms_median"] = run_native_compute_stats(C_BIN, in_path, repeats=repeats)

        py_res = run_timed([sys.executable, str(PY_BENCH), str(in_path)], warmup=1, repeats=max(3, repeats // 2))
        return {"raw_arm64": raw_res, "c_o3": c_res, "python": py_res}
    finally:
        out_p.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-way benchmarks for sensemakr-silicon")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=OUTPUT_JSON,
        help="Output JSON path (default: benchmarks/results.json)",
    )
    args = parser.parse_args()

    if not SILICON_BIN.is_file() or not C_BIN.is_file():
        raise FileNotFoundError("Build binaries missing; run scripts/verify.sh or emit/compile first")

    si_meta = measure_silicon_metadata()
    max_abs, max_rel = compute_parity_summary(BASELINE_10K)

    wl_10k = benchmark_workload(BASELINE_10K, warmup=3, repeats=15)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        scale_path = pathlib.Path(tf.name)
    try:
        scale_bytes = pack_dataset(
            N=500_000,
            K_x=12,
            K_b=6,
            M_g=51,
            has_iv=1,
            q=1.0,
            alpha=0.05,
            kd=1.0,
            ky=1.0,
            oster_rmax=0.0,
            oster_delta=1.0,
            tau0=0.0,
            grid_max_r2=0.5,
            seed=2026123102,
            bench_idx=[1, 2, 3, 4, 5, 6],
        )
        scale_path.write_bytes(scale_bytes)
        wl_scale = benchmark_workload(scale_path, warmup=2, repeats=9)
    finally:
        scale_path.unlink(missing_ok=True)

    si_ms = wl_scale["raw_arm64"]["median_ms"]
    c_ms = wl_scale["c_o3"]["median_ms"]
    py_ms = wl_scale["python"]["median_ms"]

    payload = {
        "repo": "sensemakr-silicon",
        "crate": "sensemakr",
        "domain": "econometrics",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_host": "m5",
        "engines": {
            "silicon_m5": {
                "median_ms": si_ms,
                "scale_ms_median": si_ms,
                "peak_rss_mib": wl_scale["raw_arm64"]["peak_rss_mib"],
            },
            "c_m5": {
                "median_ms": c_ms,
                "scale_ms_median": c_ms,
                "peak_rss_mib": wl_scale["c_o3"]["peak_rss_mib"],
            },
            "python_m5": {
                "median_ms": py_ms,
                "scale_ms_median": py_ms,
                "peak_rss_mib": wl_scale["python"]["peak_rss_mib"],
            },
        },
        "workloads": {
            "baseline_10k": wl_10k,
            "scale": wl_scale,
        },
        "speedups": {
            "silicon_vs_python": round(py_ms / si_ms, 2),
            "silicon_vs_c": round(c_ms / si_ms, 2),
        },
        "parity": {
            "max_abs_diff": float(f"{max_abs:.3e}"),
            "max_rel_diff": float(f"{max_rel:.3e}"),
        },
        "silicon": si_meta,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
