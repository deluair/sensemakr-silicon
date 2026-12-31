"""Render the measured README tables, or verify them against the receipt."""

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- measured:start -->"
END = "<!-- measured:end -->"


def tables(receipt):
    rows = receipt["workloads"]
    out = [
        "| Sample | n | OLS | SE | Partial R² | RV₁ | RV₁,₀.₀₅ | Oster β* | δ to zero |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, w in rows.items():
        s = w["statistics"]
        cells = [
            f"{s[k]:.6f}"
            for k in ("ols_est", "ols_se", "partial_r2", "rv_q", "rv_qa", "oster_beta_star", "oster_delta_star")
        ]
        out.append(f"| {key} | {w['rows']:,} | " + " | ".join(cells) + " |")
    out.extend(
        [
            "",
            "| Sample | IV | SE | First-stage F | 95% AR interval | IV RV₁ | IV RV₁,₀.₀₅ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, w in rows.items():
        if w["has_iv"]:
            s = w["statistics"]
            out.append(
                f"| {key} | {s['iv_est']:.6f} | {s['iv_se']:.6f} | {s['iv_fs_f']:.3f} | "
                f"[{s['iv_ar_ci_lo']:.6f}, {s['iv_ar_ci_hi']:.6f}] | "
                f"{s['iv_rv_q']:.6f} | {s['iv_rv_qa']:.6f} |"
            )
    host = receipt["host"]
    out.extend(
        [
            "",
            "## Same-host compute times",
            "",
            f"{host['chip']}, macOS {host['macos']}, {host['cores']} cores, "
            f"{host['ram_bytes'] // 2**30} GiB. Medians of {receipt['runs']} runs after one warm-up. "
            "Speedup divides each reference median by the ARM64 median. Errors are relative to the "
            "ARM64 output in absolute units.",
            "",
            "| Sample | Engine | Median ms | ARM64 speedup | Max abs. error | Abs. checksum error |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for key, w in rows.items():
        for engine, e in w["engines"].items():
            out.append(
                f"| {key} | {engine} | {e['median_ms']:.5f} | {e['speedup_vs_reference']:.2f}× | "
                f"{e['max_abs_diff']:.3e} | {e['checksum_abs_diff']:.3e} |"
            )
    return "\n".join(out)


def validate(receipt):
    assert receipt["repo"] == "sensemakr-silicon" and receipt["runs"] == 9
    assert set(receipt["workloads"]) == {"mroz", "sipp", "ff49"}
    assert receipt["silicon"]["binary_bytes"] <= 65536
    assert receipt["workloads"]["ff49"]["rows"] == 330064
    for w in receipt["workloads"].values():
        path = ROOT / "data" / w["source"]
        assert path.stat().st_size <= 3_000_000
        assert hashlib.sha256(path.read_bytes()).hexdigest() == w["sha256"]
        assert w["sha256"] in (ROOT / "data/MANIFEST.md").read_text()
        engines = w["engines"]
        assert set(engines) == {"arm64", "clang", "numpy", "R"}
        assert w["cells"] == 25 + 10 * len(w["controls"]) + 3 * (1 + w["has_iv"]) * w["grid"] ** 2
        for e in engines.values():
            assert len(e["samples_ms"]) == 9 and all(math.isfinite(t) and t > 0 for t in e["samples_ms"])
            assert e["median_ms"] == statistics.median(e["samples_ms"])
            assert e["speedup_vs_reference"] == e["median_ms"] / engines["arm64"]["median_ms"]
            assert 0 <= e["max_abs_diff"] <= 1e-10
            assert e["checksum_abs_diff"] == abs(e["checksum_mean"] - engines["arm64"]["checksum_mean"]) <= 1e-10


def main():
    receipt = json.loads((ROOT / "benchmarks/results.json").read_text())
    validate(receipt)
    path = ROOT / "README.md"
    text = path.read_text()
    expected = text.split(START)[0] + START + "\n" + tables(receipt) + "\n" + END + text.split(END)[1]
    if sys.argv[1] == "--write":
        path.write_text(expected)
        return
    assert expected == text, "stale README tables"
    live = json.loads(Path(sys.argv[1]).read_text())
    validate(live)
    assert live["silicon"] == receipt["silicon"]
    for key, w in live["workloads"].items():
        old = receipt["workloads"][key]
        for field in ("controls", "rows", "dropped", "cells", "undefined", "packed_sha256", "statistics"):
            assert w[field] == old[field], (key, field)


if __name__ == "__main__":
    main()
