"""CLI for named-column analyses and native input export."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from silicon.data import prepare
from silicon.inference import METHODS
from silicon.sensitivity import analyze


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--y", required=True)
    parser.add_argument("--d", required=True)
    parser.add_argument("--z")
    parser.add_argument("--controls", nargs="+", default=[])
    parser.add_argument("--cluster")
    parser.add_argument("--group", action="append", nargs="+", default=[], help="benchmark a block of controls")
    parser.add_argument("--direct-effect", type=float, default=0.0, help="IV direct effect per unit of instrument")
    parser.add_argument("--se", choices=METHODS, default="classical")
    parser.add_argument("--increase", action="store_true", help="move adjusted estimates away from zero")
    parser.add_argument("--pack", type=Path, help="also export the classical design for the Mach-O kernel")
    for arg, default in dict(lags=0, reps=499, seed=0, grid=0).items():
        parser.add_argument("--" + arg, type=int, default=default)
    for arg, default in dict(
        alpha=0.05, q=1.0, kd=1.0, ky=1.0, null=0.0, delta=1.0, rmax=None, limit=0.25
    ).items():
        parser.add_argument("--" + arg, type=float, default=default)
    args = parser.parse_args()
    try:
        design = prepare(args.input, args.y, args.d, args.controls, args.z, args.cluster)
        opts = {k: getattr(args, k) for k in ("alpha", "q", "kd", "ky", "null", "delta", "rmax", "grid", "limit")}
        result = analyze(
            design,
            method=args.se,
            lags=args.lags,
            reps=args.reps,
            seed=args.seed,
            reduce=not args.increase,
            groups=args.group,
            direct_effect=args.direct_effect,
            **opts,
        )
        if args.pack:
            if args.direct_effect or args.group:
                raise ValueError("group and direct-effect scenarios require the QR report")
            if args.increase or args.pack.resolve() == args.input.resolve():
                raise ValueError("export requires reduction mode and a distinct output path")
            opts.update(grid=args.grid or 51, rmax=args.rmax or 0.0)
            args.pack.write_bytes(design.pack(**opts))
        print(json.dumps(clean(result), allow_nan=False, indent=2))
    except (ValueError, OSError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
