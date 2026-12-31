"""Build and verify deterministic binary datasets and SHA-256 manifest for sensemakr-silicon."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
MAGIC_IN = b"SNMK0001"
IN_HDR_FMT = "<8s5Q8d2Q"


def pack_dataset(
    *,
    N: int,
    K_x: int,
    K_b: int,
    M_g: int,
    has_iv: int,
    q: float,
    alpha: float,
    kd: float,
    ky: float,
    oster_rmax: float,
    oster_delta: float,
    tau0: float,
    grid_max_r2: float,
    seed: int,
    bench_idx: list[int],
) -> bytes:
    rng = np.random.default_rng(seed)
    dof = N - K_x - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=dof - 1))

    # Controls X: col 0 = intercept, cols 1..K_x-1 = standardized covariates
    X = np.empty((K_x, N), dtype=np.float64)
    X[0, :] = 1.0
    for j in range(1, K_x):
        X[j, :] = rng.normal(0.0, 1.0, size=N) + 0.25 * (X[j - 1, :] if j > 1 else 0.0)

    # Unobserved confounder U (not included in X)
    u_conf = rng.normal(0.0, 0.8, size=N)
    gamma_x = np.linspace(0.35, -0.25, K_x)
    pi_x = np.linspace(0.25, -0.15, K_x)

    if has_iv:
        z_iv = rng.normal(0.0, 1.0, size=N) + 0.2 * X[1, :]
        d = (
            0.5 * z_iv
            + sum(pi_x[j] * X[j, :] for j in range(K_x))
            + 0.45 * u_conf
            + rng.normal(0.0, 0.7, size=N)
        )
    else:
        z_iv = None
        d = sum(pi_x[j] * X[j, :] for j in range(K_x)) + 0.45 * u_conf + rng.normal(0.0, 0.8, size=N)

    tau_true = 1.25
    y = (
        tau_true * d
        + sum(gamma_x[j] * X[j, :] for j in range(K_x))
        + 0.55 * u_conf
        + rng.normal(0.0, 1.1, size=N)
    )

    header = struct.pack(
        IN_HDR_FMT,
        MAGIC_IN,
        N,
        K_x,
        K_b,
        M_g,
        has_iv,
        q,
        t_crit,
        kd,
        ky,
        oster_rmax,
        oster_delta,
        tau0,
        grid_max_r2,
        0,
        0,
    )
    parts = [header, y.astype("<f8").tobytes(), d.astype("<f8").tobytes()]
    if has_iv and z_iv is not None:
        parts.append(z_iv.astype("<f8").tobytes())
    parts.append(X.astype("<f8").tobytes())
    parts.append(np.array(bench_idx, dtype="<u8").tobytes())
    return b"".join(parts)


def build_all() -> dict:
    specs = [
        {
            "file": "data/sensemakr_ols_iv_10k.bin",
            "description": (
                "Primary OLS + 2SLS/IV + AR + Oster sensitivity fixture "
                "(N=10,000, K_x=8, K_b=4, M_g=21)"
            ),
            "params": {
                "N": 10_000,
                "K_x": 8,
                "K_b": 4,
                "M_g": 21,
                "has_iv": 1,
                "q": 1.0,
                "alpha": 0.05,
                "kd": 1.0,
                "ky": 1.0,
                "oster_rmax": 0.0,
                "oster_delta": 1.0,
                "tau0": 0.0,
                "grid_max_r2": 0.5,
                "seed": 20261231,
                "bench_idx": [1, 2, 3, 4],
            },
        },
        {
            "file": "data/sensemakr_edge_ols.bin",
            "description": (
                "Edge OLS + cubic Oster fixture with odd N, odd M_g, q=0.5, delta=1.5 "
                "(N=121, K_x=4, K_b=2, M_g=11)"
            ),
            "params": {
                "N": 121,
                "K_x": 4,
                "K_b": 2,
                "M_g": 11,
                "has_iv": 0,
                "q": 0.5,
                "alpha": 0.05,
                "kd": 2.0,
                "ky": 1.5,
                "oster_rmax": 0.90,
                "oster_delta": 1.5,
                "tau0": 0.1,
                "grid_max_r2": 0.6,
                "seed": 991231,
                "bench_idx": [1, 3],
            },
        },
    ]

    entries = []
    for sp in specs:
        payload = pack_dataset(**sp["params"])
        out_path = ROOT / sp["file"]
        out_path.write_bytes(payload)
        entries.append(
            {
                "file": sp["file"],
                "description": sp["description"],
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "params": sp["params"],
            }
        )
    manifest = {"format": "SNMK0001", "files": entries}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def check_manifest() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        p = ROOT / entry["file"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing fixture: {p}")
        data = p.read_bytes()
        if len(data) != entry["size_bytes"]:
            raise AssertionError(f"Size mismatch for {entry['file']}: {len(data)} != {entry['size_bytes']}")
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry["sha256"]:
            raise AssertionError(f"SHA-256 mismatch for {entry['file']}: {digest} != {entry['sha256']}")
    print(f"Verified {len(manifest['files'])} manifest SHA-256 receipts.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or check sensemakr-silicon binary fixtures")
    parser.add_argument("--check", action="store_true", help="Verify manifest SHA-256 receipts")
    args = parser.parse_args()
    if args.check:
        check_manifest()
    else:
        m = build_all()
        print(f"Built {len(m['files'])} fixtures and wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
