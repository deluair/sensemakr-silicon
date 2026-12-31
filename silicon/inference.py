"""Single-coefficient sandwich estimators for OLS and just-identified IV."""

import numpy as np
from scipy import linalg

METHODS = ("classical", "HC0", "HC1", "HC2", "HC3", "CRV1", "CRV2", "CRV3", "HAC", "bootstrap")


def cluster_blocks(groups):
    if groups is None or len(np.unique(groups)) < 2:
        raise ValueError("cluster inference needs at least two groups")
    order = np.argsort(groups, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(groups[order])) + 1)


def correction(u, v, e, kind):
    """H_g = U_g V_g'. Columns of full V are orthonormal.

    CRV2 whitens the actual residual covariance under iid errors.
    CRV3 solves (I-H_gg) a_g=e_g. Reduce both to the span of [U_g,V_g]
    to avoid allocating cluster-size squared matrices.
    """
    basis, r = linalg.qr(np.column_stack((u, v)), mode="economic")
    a, b = np.hsplit(r, 2)
    h = a @ b.T
    z = basis.T @ e
    if kind == "CRV2":
        w, p = linalg.eigh(np.eye(len(h)) - h - h.T + a @ a.T)
        if w[0] <= 1e-12:
            raise ValueError("singular cluster residual covariance")
        adjusted = p @ ((p.T @ z) / np.sqrt(w))
    else:
        m = np.eye(len(h)) - h
        if linalg.svdvals(m)[-1] <= 1e-12:
            raise ValueError("cluster deletion destroys identification")
        adjusted = linalg.solve(m, z)
    return e + basis @ (adjusted - z)


def standard_error(q, d, z, e, method, groups=None, lags=0):
    """d and z are control residuals, z=d for ordinary least squares."""
    n = len(e)
    df = n - q.shape[1] - 1
    instrument = z / linalg.norm(z)
    scale = instrument @ d
    weights = instrument / scale
    if method == "classical":
        return linalg.norm(e) / np.sqrt(df) / abs(scale)
    score = weights * e
    if method == "HAC":
        if not isinstance(lags, int) or not 0 <= lags < n:
            raise ValueError("HAC lags must be an integer in [0,n)")
        meat = score @ score
        for j in range(1, lags + 1):
            meat += 2 * (1 - j / (lags + 1)) * (score[j:] @ score[:-j])
        return np.sqrt(max(0, meat))
    if method in ("HC0", "HC1"):
        return linalg.norm(score) * (np.sqrt(n / df) if method == "HC1" else 1)
    if method in ("HC2", "HC3"):
        hq = np.einsum("ij,ij->i", q, q)
        fitted = d / scale
        if method == "HC2":
            variance = 1 - hq - 2 * fitted * instrument + fitted**2
            if np.min(variance) <= 1e-12:
                raise ValueError("singular residual variance")
            return linalg.norm(score / np.sqrt(variance))
        denom = 1 - hq - fitted * instrument
        if np.min(abs(denom)) <= 1e-12:
            raise ValueError("row deletion destroys identification")
        return linalg.norm(score / denom)
    if method not in ("CRV1", "CRV2", "CRV3"):
        raise ValueError("unknown covariance method")
    blocks = cluster_blocks(groups)
    g = len(blocks)
    if method == "CRV1":
        return linalg.norm(np.bincount(groups, weights=score)) * np.sqrt(g / (g - 1) * (n - 1) / df)
    u = np.column_stack((q, d / scale))
    v = np.column_stack((q, instrument))
    scores = [weights[ix] @ correction(u[ix], v[ix], e[ix], method) for ix in blocks]
    return linalg.norm(scores) * (np.sqrt((g - 1) / g) if method == "CRV3" else 1)


def bootstrap(design, reps, seed, alpha, direct_effect):
    """Pairs bootstrap by observation or whole cluster, refitting nuisance slopes each time."""
    if reps < 2:
        raise ValueError("need at least two bootstrap draws")
    rng = np.random.default_rng(seed)
    blocks = cluster_blocks(design.cluster) if design.cluster is not None else None
    n = len(design.d)
    data = np.column_stack((design.y, design.d, design.z if design.z is not None else design.d))
    estimates = []
    for _ in range(reps):
        if blocks is None:
            ix = rng.integers(n, size=n)
        else:
            ix = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        x = design.x[ix]
        a = data[ix]
        a -= a.mean(axis=0)
        coef, _, rank, _ = linalg.lstsq(x, a, cond=1e-10)
        y, d, z = (a - x @ coef).T
        if (
            rank < x.shape[1]
            or linalg.norm(d) <= 1e-10 * linalg.norm(a[:, 1])
            or linalg.norm(z) <= 1e-10 * linalg.norm(a[:, 2])
            or abs(z @ d) <= 1e-12 * linalg.norm(z) * linalg.norm(d)
        ):
            continue
        estimates.append([d @ y / (d @ d), z @ (y - direct_effect * z) / (z @ d)])
    if len(estimates) < 2:
        raise ValueError("insufficient identified bootstrap draws")
    samples = np.asarray(estimates)
    return dict(
        seed=seed,
        reps=reps,
        skipped=reps - len(samples),
        unit="cluster" if blocks is not None else "row",
        **{
            key: dict(
                se=samples[:, i].std(ddof=1),
                percentile_ci=np.quantile(samples[:, i], [alpha / 2, 1 - alpha / 2]).tolist(),
            )
            for i, key in enumerate(["ols", "iv"] if design.z is not None else ["ols"])
        },
    )
