"""Standalone Python (NumPy/SciPy) CLI runner for sensemakr-silicon benchmarking."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.sensemakr_oracle import load_input_bin, run_oracle


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: bench_sensemakr.py <input.bin>")
    inp = load_input_bin(pathlib.Path(sys.argv[1]))
    res = run_oracle(inp)
    print(
        f"OLS_EST={res['ols_est']:.9f} RV_Q={res['rv_q']:.9f} "
        f"IV_EST={res['iv_est']:.9f} OSTER_BETA={res['oster_beta_star']:.9f}"
    )


if __name__ == "__main__":
    main()
