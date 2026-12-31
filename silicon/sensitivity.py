"""Partial R-squared sensitivity, confidence sets and coefficient stability."""

import math

import numpy as np
from scipy import linalg, stats

from silicon.inference import bootstrap, standard_error


def robustness(t, df, q=1.0, alpha=0.05):
    if df <= 1 or q <= 0 or not 0 < alpha <= 1 or not np.isfinite([t, df, q]).all():
        raise ValueError("invalid t, df, q or alpha")
    f = q * abs(t) / math.sqrt(df)
    c = abs(stats.t.isf(alpha / 2, df - 1)) / math.sqrt(df - 1) if alpha < 1 else 0.0

    def rv(x):
        return 0.0 if x <= 0 else 2 / (1 + math.hypot(1, 2 / x))

    extreme = (f / math.hypot(1, f)) ** 2
    xa = max(0.0, extreme - (c / math.hypot(1, f)) ** 2)
    return dict(rv_q=rv(f), rv_qa=xa if f * c > 1 and f > c else rv(f - c), extreme=extreme, extreme_alpha=xa)


def ar_set(g, pi, vr, vs, cov, critical):
    """Invert |g - h*pi| <= critical * SE(g - h*pi), including disjoint sets.

    Each pair is a closed interval. None denotes an infinite endpoint.
    """
    k = critical**2
    a = pi * pi - k * vs
    b = 2 * (k * cov - g * pi)
    c = g * g - k * vr
    if a == 0:
        if b == 0:
            return [[None, None]] if c <= 0 else []
        return [[None, -c / b]] if b > 0 else [[-c / b, None]]
    disc = 4 * k * (pi * pi * vr + g * g * vs - 2 * g * pi * cov - k * (vs * vr - cov * cov))
    if disc < 0 or (a < 0 and disc == 0):
        return [[None, None]] if a < 0 else []
    t = -0.5 * (b + math.copysign(math.sqrt(disc), b))
    lo, hi = sorted([t / a, c / t if t else 0.0])
    return [[lo, hi]] if a > 0 else [[None, lo], [hi, None]]


def oster(beta, short, r2, rshort, vy, vd, tx, rmax, delta, null):
    """Solve for standardized bias to avoid unit-dependent degree selection."""
    top = min(1.0, 1.3 * r2) if rmax is None else rmax
    if not r2 <= top <= 1:
        raise ValueError("Rmax must lie between full R² and 1")
    dr = r2 - rshort
    gap = top - r2
    if dr <= 1e-14:
        return dict(status="no incremental explanatory power", rmax=top, roots=[])
    unit = math.sqrt(vy / vd)
    shift = (short - beta) / unit
    t = tx / vd
    b = (beta - null) / unit
    denom = (shift + (1 - t) * b) * (gap + b * b * t)
    numerator = b * t * (dr + (shift + b) ** 2 - b * b * t)
    coefs = [
        (delta - 1) * t * (1 - t),
        (delta - 2) * t * shift,
        delta * (1 - t) * gap - t * (dr + shift**2),
        delta * shift * gap,
    ]
    roots = []
    for root in np.roots(coefs):
        if abs(root.imag) > 1e-8 * (1 + abs(root.real)):
            continue
        bias = root.real
        # Exclude roots annihilating the observed index or clearing a zero denominator.
        if dr + (shift + bias) ** 2 - t * bias * bias <= 1e-13:
            continue
        if gap > 0 and abs(shift + (1 - t) * bias) <= 1e-13 * max(abs(shift), abs((1 - t) * bias)):
            continue
        roots.append(beta - unit * bias)
    roots = sorted(set(roots))
    return dict(
        status="ok" if roots else "no admissible root",
        rmax=top,
        delta=delta,
        delta_star=numerator / denom if denom else None,
        roots=roots,
        nearest=min(roots, key=lambda x: abs(x - beta), default=None),
        approximate=beta - delta * (short - beta) * gap / dr,
    )


def adjust(b, se, df, u, v, null=0.0, reduce=True):
    shift = math.copysign(se * math.sqrt(df), b) * np.sqrt(u * v / (1 - u))
    estimate = b - shift if reduce else b + shift
    std = se * np.sqrt(df / (df - 1) * (1 - v) / (1 - u))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(std > 0, (estimate - null) / std, np.nan)
    return dict(estimate=estimate, se=std, t=t)


def benchmarks(x, names, d, y, kd, ky, null, reduce, groups):
    # Recover partial R² from the two QR fits including the benchmark column.
    def fit(w, a):
        q, r = linalg.qr(w, mode="economic")
        coef = linalg.solve_triangular(r, q.T @ a)
        err = a - w @ coef
        inv = linalg.solve_triangular(r, np.eye(len(r)))
        v = np.sum(inv**2, axis=1) * (err @ err)
        return coef, np.sqrt(v / (len(a) - len(r))), coef**2 / (coef**2 + v)

    _, _, rd = fit(x, d)
    b, se, ry = fit(np.column_stack((x, d)), y)

    def scenario(u, v):
        if u >= 1:
            return dict(status="infeasible treatment strength")
        v = min(v, 1.0)
        adj = adjust(b[-1], se[-1], len(y) - len(b), u, v, null, reduce)
        return dict(r2_exposure=u, r2_outcome=v, **adj)

    def block_r2(w, a, keep):
        # Partial R² from nested residual sums for a user-defined block.
        def rss(m):
            basis = linalg.qr(m, mode="economic")[0]
            e = a - basis @ (basis.T @ a)
            return e @ e

        return np.clip(1 - rss(w) / rss(w[:, keep]), 0.0, 1.0)

    strengths = list(zip(names, rd[1:], ry[1:-1]))
    for block in groups:
        if len(set(block)) < 2 or not set(block).issubset(names):
            raise ValueError("each benchmark group needs at least two retained controls")
        keep = [True] + [name not in block for name in names]
        label = " + ".join(block)
        if any(label == item[0] for item in strengths):
            raise ValueError("duplicate benchmark label")
        strengths.append((label, block_r2(x, d, keep), block_r2(np.column_stack((x, d)), y, keep + [True])))
    rows = {}
    for name, r, s in strengths:
        u = kd * r / (1 - r) if r < 1 else math.inf
        formal = dict(status="infeasible treatment strength")
        if u < 1:
            rho2 = u * r / (1 - kd * r)
            if rho2 < 1:
                formal = scenario(
                    u, (math.sqrt(ky) + math.sqrt(rho2)) ** 2 / (1 - rho2) * s / (1 - s) if s < 1 else 1.0
                )
        rows[name] = dict(partial_exposure=r, partial_outcome=s, informal=scenario(kd * r, ky * s), formal=formal)
    return rows


def analyze(
    design,
    *,
    method="classical",
    lags=0,
    reps=499,
    seed=0,
    alpha=0.05,
    q=1.0,
    kd=1.0,
    ky=1.0,
    null=0.0,
    delta=1.0,
    rmax=None,
    grid=0,
    limit=0.25,
    reduce=True,
    direct_effect=0.0,
    groups=(),
):
    """Return classical sensitivity geometry and separately labeled sampling inference."""
    if (
        not np.isfinite([alpha, q, kd, ky, null, delta, limit, direct_effect]).all()
        or not 0 < alpha < 1
        or q <= 0
        or min(kd, ky) < 0
        or not 0 <= grid <= 501
        or not 0 <= limit < 1
    ):
        raise ValueError("invalid sensitivity parameters")
    if direct_effect and design.z is None:
        raise ValueError("a direct effect requires an instrument")
    df = design.df
    x = design.x
    basis, r = linalg.qr(x, mode="economic")

    def center(v):
        return v - v.mean()

    def residual(v):
        return v - basis @ (basis.T @ v)

    yc, dc = center(design.y), center(design.d)
    y, d = residual(yc), residual(dc)
    n = len(d)
    norm = linalg.norm
    beta = d @ y / (d @ d)
    e = y - beta * d
    if norm(e) <= 1e-12 * norm(y):
        raise ValueError("perfect outcome fit")
    se = norm(e) / math.sqrt(df) / norm(d)
    short = dc @ yc / (dc @ dc)
    r2 = 1 - (norm(e) / norm(yc)) ** 2
    rs = (dc @ yc / norm(yc) / norm(dc)) ** 2
    leverage = np.sum(basis**2, axis=1) + d * d / (d @ d)
    out = dict(
        n=n,
        missing=design.missing,
        df=df,
        controls=design.names,
        aliased=design.aliased,
        control_condition=np.linalg.cond(r),
        max_leverage=leverage.max(),
        clusters=None if design.cluster is None else len(np.unique(design.cluster)),
        method=method,
        alpha=alpha,
        q=q,
        null=null,
        kd=kd,
        ky=ky,
        reduce=reduce,
    )
    if method == "bootstrap":
        out["bootstrap"] = bootstrap(design, reps, seed, alpha, direct_effect)
    if method == "HAC":
        out["lags"] = lags

    def sampling(key, z, err):
        if method == "bootstrap":
            return out["bootstrap"][key]["se"]
        return standard_error(basis, d, z, err, method, design.cluster, lags)

    out["ols"] = dict(
        estimate=beta,
        se=sampling("ols", d, e),
        classical_se=se,
        partial_r2=(d @ y / norm(y) / norm(d)) ** 2,
        r2=r2,
        short=short,
        r2_short=rs,
        **robustness(beta / se, df, q, alpha),
    )
    out["oster"] = oster(beta, short, r2, rs, yc @ yc, dc @ dc, d @ d, rmax, delta, null)
    out["benchmarks"] = benchmarks(x, design.names, dc, yc, kd, ky, null, reduce, groups)
    if grid:
        axis = np.linspace(0, limit, grid)
        u, v = np.meshgrid(axis, axis, indexing="ij")
        out["axis"] = axis
        out["ols_grid"] = adjust(beta, se, df, u, v, null, reduce)
    if design.z is None:
        return out
    zc = center(design.z)
    z = residual(zc)
    # Remove a posited linear direct channel before testing the remaining
    # violations. Keep the original OLS regression as the comparison.
    y = y - direct_effect * z
    yc = yc - direct_effect * zc
    if norm(y) == 0:
        raise ValueError("direct effect absorbs outcome")
    zz = z @ z
    pi = z @ d / zz
    g = z @ y / zz
    fs, rf = d - pi * z, y - g * z
    if min(norm(fs) / norm(d), norm(rf) / norm(y)) <= 1e-12:
        raise ValueError("perfect first stage or reduced form")
    vs, vr, cov = np.array([fs @ fs, rf @ rf, fs @ rf]) / (df * zz)

    def ar(h):
        std = norm(rf - h * fs) / math.sqrt(df * zz)
        if std == 0:
            raise ValueError("degenerate Anderson-Rubin residual")
        return g - h * pi, std

    phi, sp = ar(null)
    iv = dict(
        direct_effect=direct_effect,
        first_stage=pi,
        first_stage_F=pi * pi / vs,
        partial_r2=(z @ d / norm(z) / norm(d)) ** 2,
        reduced_form=g,
        reduced_form_t=g / math.sqrt(vr),
        ar_t=phi / sp,
        ar_set=ar_set(g, pi, vr, vs, cov, stats.t.isf(alpha / 2, df)),
        fs_sensitivity=robustness(pi / math.sqrt(vs), df, 1, alpha),
        rf_sensitivity=robustness(g / math.sqrt(vr), df, 1, alpha),
    )
    out["iv"] = iv
    if abs(z @ d) > 1e-12 * norm(z) * norm(d):
        b = g / pi
        h = (1 - q) * b
        num, den = ar(h)
        target = robustness(num / den, df, 1, alpha)
        iv.update(
            estimate=b,
            se=sampling("iv", z, y - b * d),
            classical_se=ar(b)[1] / abs(pi),
            target=h,
            target_sensitivity=target,
            **{k: min(val, iv["fs_sensitivity"][k]) for k, val in target.items()},
        )
    else:
        iv.update(estimate=None, status="unidentified first stage")
    out["iv_benchmarks"] = benchmarks(x, design.names, zc, yc - null * dc, kd, ky, 0, reduce, groups)
    if grid:
        ivgrid = adjust(phi, sp, df, u, v, 0, reduce)
        thresholds = np.sqrt(df * u * v / (1 - u))
        # Joint violation strength enters through the instrument and Y(h) partial R².
        ivgrid["estimate_sets"] = [[ar_set(g, pi, vr, vs, cov, c) for c in row] for row in thresholds]
        # Maximize the adjusted AR acceptance threshold over all outcome
        # strengths up to v, including the interior stationary point.
        tc = stats.t.isf(alpha / 2, df - 1)
        vmax = np.minimum(v, u / (u + tc**2 / (df - 1)))
        crit = np.sqrt(df * u * vmax / (1 - u)) + tc * np.sqrt(df / (df - 1) * (1 - vmax) / (1 - u))
        ivgrid["confidence_sets"] = [[ar_set(g, pi, vr, vs, cov, c) for c in row] for row in crit]
        out["ar_grid"] = ivgrid
    return out
