"""Named, complete-case designs shared by the CLI and binary exporter."""

import gzip
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, stats

from silicon.wire import IN_HDR_FMT, MAGIC_IN


def read_table(path):
    path = Path(path)
    if path.name.lower().removesuffix(".gz").endswith(".json"):
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig") as f:
            records = json.load(f)
        if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
            raise ValueError("JSON must be an array of records")
        return pd.DataFrame(records)
    return pd.read_csv(path, na_values=[".", "null", "N/A"], low_memory=False)


@dataclass
class Design:
    y: np.ndarray
    d: np.ndarray
    z: np.ndarray | None
    x: np.ndarray
    names: list[str]
    aliased: list[str]
    missing: int
    cluster: np.ndarray | None

    @property
    def df(self):
        return len(self.y) - self.x.shape[1] - 1

    def pack(self, *, grid=51, limit=0.25, alpha=0.05, q=1.0, kd=1.0, ky=1.0, rmax=0.0, delta=1.0, null=0.0):
        """Serialize a conditioned full-rank design. Centering preserves all slopes."""
        if self.x.shape[1] > 32 or not 1 <= grid <= 101:
            raise ValueError("native limits are 31 controls and grid size 1..101")
        if not np.isfinite([alpha, limit, kd, ky, q, delta, rmax, null]).all() or not 0 <= rmax <= 1:
            raise ValueError("invalid parameters or Rmax")
        if not 0 < alpha < 1 or not 0 <= limit < 1 or min(kd, ky) < 0 or q <= 0:
            raise ValueError("invalid sensitivity parameters")
        header = struct.pack(
            IN_HDR_FMT,
            MAGIC_IN,
            len(self.y),
            self.x.shape[1],
            len(self.names),
            grid,
            int(self.z is not None),
            q,
            stats.t.isf(alpha / 2, self.df - 1),
            kd,
            ky,
            rmax,
            delta,
            null,
            limit,
            stats.t.isf(alpha / 2, self.df),
            0,
        )

        def condition(a):
            # Preserve exact binary/integer sums for ordinary regressors.
            # Large location shifts cause cancellation in normal equations.
            return a - a.mean() if abs(a.mean()) > 100 * a.std() else a

        columns = [self.y - self.y.mean(), condition(self.d)]
        if self.z is not None:
            columns.append(condition(self.z))
        return (
            header
            + np.asarray(columns, dtype="<f8").tobytes()
            + self.x.astype("<f8", copy=False).tobytes(order="F")
            + np.arange(1, self.x.shape[1], dtype="<u8").tobytes()
        )


def prepare(data, y, d, controls=(), z=None, cluster=None, tolerance=1e-10):
    """Pivot only the nuisance columns, never drop the exposure or IV silently."""
    if not isinstance(data, pd.DataFrame):
        data = read_table(data)
    labels = [y, d] + ([] if z is None else [z]) + list(controls)
    if len(set(labels)) != len(labels) or not data.columns.is_unique:
        raise ValueError("model variables must be distinct")
    if not 0 < tolerance < 1:
        raise ValueError("invalid rank tolerance")
    cols = labels + ([] if cluster is None else [cluster])
    absent = set(cols) - set(data.columns)
    if absent:
        raise ValueError(f"unknown columns: {sorted(absent)}")
    frame = data[labels].replace(r"(?i)^\s*(?:na|n/a|nan|null|\.)?\s*$", np.nan, regex=True)
    values = frame.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(values).all(axis=1)
    groups = None
    if cluster is not None:
        valid &= data[cluster].notna().to_numpy()
        groups = pd.factorize(data.loc[valid, cluster])[0]
    a = values[valid]
    n = len(a)
    if n < 4:
        raise ValueError("insufficient complete cases")
    k = 2 + int(z is not None)
    xc = a[:, k:] - a[:, k:].mean(axis=0)
    xc[:, np.ptp(a[:, k:], axis=0) == 0] = 0
    scale = np.linalg.norm(xc, axis=0)
    xc /= np.where(scale > 0, scale, 1)
    _, r, piv = linalg.qr(xc, mode="economic", pivoting=True)
    keep = sorted(piv[: np.count_nonzero(abs(r.diagonal()) > tolerance)])
    names = [controls[j] for j in keep]
    x = np.column_stack([np.ones(n), xc[:, keep] * np.sqrt(n)])
    if n - x.shape[1] <= 2:
        raise ValueError("need at least two residual degrees of freedom")
    q = linalg.qr(x, mode="economic")[0]
    for j in range(k):
        v = a[:, j] - a[:, j].mean()
        if np.ptp(a[:, j]) == 0 or np.linalg.norm(v - q @ (q.T @ v)) <= tolerance * np.linalg.norm(v):
            raise ValueError(f"{labels[j]} is constant or absorbed by controls")
    return Design(
        a[:, 0],
        a[:, 1],
        a[:, 2] if z is not None else None,
        x,
        names,
        [c for c in controls if c not in names],
        int((~valid).sum()),
        groups,
    )
