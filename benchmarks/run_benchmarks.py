"""Warm compute timings. Compare all 25 statistics, benchmark rows and surface cells."""

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

for var in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.python.sensemakr_oracle import run_oracle
from benchmarks.workloads import DATA, FILES, make
from silicon.wire import load_input_bin, load_output_bin

RUNS = 9
ARM = ROOT / "build/silicon_sensemakr"
C = ROOT / "build/c_sensemakr"
ENGINES = ["arm64", "clang", "numpy", "R"]


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata():
    dis = output("otool", "-tvj", ARM)
    return dict(
        binary_bytes=ARM.stat().st_size,
        sha256=sha(ARM),
        neon_2d=len(re.findall(r"\.2d\b", dis)),
        instructions=len(re.findall(r"^[0-9a-f]{16}\t", dis, re.M)),
    )


def vector(result, keys):
    return np.concatenate([np.ravel(result[key]) for key in keys])


def compare(a, b):
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)) or np.isinf(b).any():
        raise ValueError("parity shape, infinity or undefined-cell mismatch")
    diff = np.abs(a - b)
    idx = int(np.nanargmax(diff))
    if diff[idx] > 1e-10:
        raise ValueError(f"parity failed at {idx}: {a[idx]} vs {b[idx]} (diff {diff[idx]})")
    return float(diff[idx])


def bench(name, tmp):
    design = make(name)
    src = tmp / "in.bin"
    src.write_bytes(design.pack())
    inp = load_input_bin(src)
    times = {e: [] for e in ENGINES}
    values = {}
    counters = {}
    dest = tmp / "out.bin"
    # Rotate native engine order. Both time from after mapped input validation
    # through the last output array, using the same hardware counter.
    for i in range(RUNS + 1):
        for engine, exe in list(zip(ENGINES, [ARM, C]))[:: (-1) ** i]:
            subprocess.run([exe, src, dest], check=True)
            r = load_output_bin(dest)
            counters[engine] = r["cntfrq"]
            if not i and engine == "arm64":
                keys = list(r)[list(r).index("ols_est") :]
                stats = {k: r[k] for k in keys if np.isscalar(r[k])}
            check(engine, vector(r, keys), r["ms_compute"], i, values, times)
    for i in range(RUNS + 1):
        start = time.perf_counter_ns()
        result = run_oracle(inp)
        ms = (time.perf_counter_ns() - start) / 1e6
        check("numpy", vector(result, keys), ms, i, values, times)
    elapsed = output("Rscript", "--vanilla", "baselines/r/benchmark.R", src, tmp / "r", str(RUNS))
    for i, t in enumerate(elapsed.splitlines(), 1):
        check("R", np.fromfile(tmp / f"r{i}"), float(t), i, values, times)
    engines = {}
    for engine, v in values.items():
        samples = times[engine]
        assert len(samples) == RUNS and min(samples) > 0
        median = statistics.median(samples)
        engines[engine] = dict(
            samples_ms=samples,
            median_ms=median,
            speedup_vs_reference=median / statistics.median(times["arm64"]),
            max_abs_diff=compare(values["arm64"], v),
            checksum_mean=float(np.nanmean(v)),
            checksum_abs_diff=abs(float(np.nanmean(v) - np.nanmean(values["arm64"]))),
            output_sha256=hashlib.sha256(v.tobytes()).hexdigest(),
        )
    return dict(
        native_counter_hz=counters,
        source=FILES[name],
        sha256=sha(DATA / FILES[name]),
        packed_sha256=sha(src),
        rows=len(design.y),
        dropped=design.missing,
        controls=design.names,
        has_iv=bool(inp["has_iv"]),
        grid=inp["M_g"],
        cells=len(v),
        undefined=int(np.isnan(v).sum()),
        statistics=stats,
        engines=engines,
    )


def check(engine, v, ms, i, values, times):
    if engine in values:
        np.testing.assert_array_equal(values[engine], v)
    values[engine] = v
    if i:
        times[engine].append(ms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/results.json")
    args = parser.parse_args()
    os.chdir(ROOT)
    host = dict(
        chip=output("sysctl", "-n", "machdep.cpu.brand_string"),
        arch=platform.machine(),
        macos=platform.mac_ver()[0],
        cores=int(output("sysctl", "-n", "hw.ncpu")),
        ram_bytes=int(output("sysctl", "-n", "hw.memsize")),
    )
    packages = output(
        "Rscript",
        "--vanilla",
        "-e",
        '.libPaths(c("build/rlib",.libPaths()));cat(R.version.string,as.character(packageVersion("sensemakr")),'
        'as.character(packageVersion("iv.sensemakr")),sep="\\n")',
    ).splitlines()
    versions = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        clang=output("clang", "--version").splitlines()[0],
        R=packages[0],
        sensemakr=packages[1],
        iv_sensemakr=packages[2],
    )
    with tempfile.TemporaryDirectory() as directory:
        workloads = {name: bench(name, Path(directory)) for name in FILES}
    receipt = dict(
        repo="sensemakr-silicon",
        measured_at_utc=datetime.now(timezone.utc).isoformat(),
        host=host,
        versions=versions,
        clang_flags="-O3 -mcpu=native -Wall -Wextra -Werror -lm",
        runs=RUNS,
        warmups=1,
        timing="compute only, single-thread BLAS requested, inputs resident, outputs in memory",
        silicon=metadata(),
        clang_binary_sha256=sha(C),
        workloads=workloads,
    )
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    for name, w in workloads.items():
        print(name, [(e, round(v["median_ms"], 5), v["max_abs_diff"]) for e, v in w["engines"].items()])


if __name__ == "__main__":
    main()
