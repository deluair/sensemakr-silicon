"""Independent QR, sandwich, bootstrap and weak-IV checks."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from linearmodels.iv import IV2SLS
from scipy import linalg

from benchmarks.workloads import DATA, make
from silicon.data import prepare
from silicon.sensitivity import analyze, ar_set, robustness
from silicon.wire import load_output_bin


def test_import_and_export(tmp_path):
    frame = pd.read_csv(DATA / "mroz.csv")
    frame["duplicate"] = 2 * frame.exper
    frame["constant"] = 0.1
    frame["exper"] = frame.exper.astype(float)
    frame.loc[0, "exper"] = np.inf
    frame.loc[1, "lwage"] = np.nan
    for suff in ("json", "csv.gz"):
        p = tmp_path / f"data.{suff}"
        if suff == "json":
            frame.to_json(p, orient="records")
        else:
            frame.to_csv(p, index=False)
        packed = tmp_path / "input.bin"
        result = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "silicon",
                    p,
                    "--y",
                    "lwage",
                    "--d",
                    "educ",
                    "--z",
                    "fatheduc",
                    "--controls",
                    "exper",
                    "duplicate",
                    "constant",
                    "expersq",
                    "--pack",
                    packed,
                    "--grid",
                    "6",
                    "--q",
                    "0.4",
                    "--null",
                    "0.05",
                ]
            )
        )
        assert result["n"] == 426 and result["missing"] == 327
        assert len(result["aliased"]) == 2 and "constant" in result["aliased"]
        for engine in ("silicon", "c"):
            dest = tmp_path / "result.bin"
            subprocess.run([f"build/{engine}_sensemakr", packed, dest], check=True)
            native = load_output_bin(dest)
            for key in ("rv_q", "rv_qa"):
                assert native["iv_" + key] == pytest.approx(result["iv"][key], abs=1e-11)
            np.testing.assert_allclose(native["grid_iv_ar_t"], result["ar_grid"]["t"], atol=1e-11)
            np.testing.assert_allclose(native["grid_adj_est"], result["ols_grid"]["estimate"], atol=1e-11)


@pytest.mark.parametrize("method", ["HC0", "HC1", "HC2", "HC3", "CRV1", "HAC"])
def test_sandwich(method):
    a = make("mroz")
    a.cluster = np.arange(len(a.y)) // 11
    v = analyze(a, method=method, lags=5)
    kind, kw = {"CRV1": ("cluster", dict(groups=a.cluster)), "HAC": ("HAC", dict(maxlags=5))}.get(
        method, (method, {})
    )
    ref = sm.OLS(a.y, np.column_stack((a.x, a.d))).fit(cov_type=kind, cov_kwds=kw)
    assert abs(ref.bse[-1] - v["ols"]["se"]) < 1e-12
    if method in ("HC0", "HC1", "CRV1", "HAC"):
        kind, kw = {
            "CRV1": ("clustered", dict(clusters=a.cluster)),
            "HAC": ("kernel", dict(kernel="bartlett", bandwidth=5)),
        }.get(method, ("robust", {}))
        ref = IV2SLS(a.y, a.x, a.d, a.z).fit(cov_type=kind, debiased=method in ("HC1", "CRV1"), **kw)
        assert abs(ref.std_errors.iloc[-1] - v["iv"]["se"]) < 1e-10


@pytest.mark.parametrize("kind", ["CRV2", "CRV3"])
def test_cluster_adjustment_dense(kind):
    a = make("mroz")
    a.cluster = np.arange(len(a.d)) // 17
    out = analyze(a, method=kind)
    w = np.column_stack((a.x, a.d))
    for label, instrument in (("ols", a.d), ("iv", a.z)):
        z = np.column_stack((a.x, instrument))
        bread = linalg.solve(z.T @ w, z.T)
        m = np.eye(len(a.d)) - w @ bread
        e = m @ a.y
        scores = []
        for group in np.unique(a.cluster):
            rows = a.cluster == group
            if kind == "CRV2":
                cov = m[rows] @ m[rows].T
                u = linalg.solve(linalg.sqrtm(cov), e[rows])
            else:
                u = linalg.solve(m[rows][:, rows], e[rows])
            scores.append(bread[-1, rows] @ u)
        factor = 1 if kind == "CRV2" else (len(scores) - 1) / len(scores)
        assert abs(out[label]["se"] - np.sqrt(factor) * linalg.norm(scores)) < 1e-11


def test_bootstrap():
    a = make("mroz")
    for cluster in (None, np.arange(len(a.d)) // 20):
        a.cluster = cluster
        b = analyze(a, method="bootstrap", seed=41, reps=45)["bootstrap"]
        assert b == analyze(a, method="bootstrap", seed=41, reps=45)["bootstrap"]
        assert b["iv"]["se"] > 0 and b["ols"]["se"] > 0
        assert b["unit"] == ("row" if cluster is None else "cluster")


def test_sets_oster_and_contours():
    assert ar_set(1, 0, 1, 1, 0, 2) == [[None, None]]
    assert ar_set(1, 1, 1, 1, 0, 1) == [[0, None]]
    assert ar_set(3, 0, 1, 1, 0, 1) == [[None, pytest.approx(-np.sqrt(8))], [np.sqrt(8), None]]
    a = make("mroz")
    v = analyze(a, grid=5, limit=0.8)
    assert len(v["oster"]["roots"]) == 2
    for root in v["oster"]["roots"]:
        assert abs(analyze(a, null=root)["oster"]["delta_star"] - 1) < 1e-9
    assert v["iv"]["rv_qa"] == 0
    assert v["ar_grid"]["estimate_sets"][0][0][0][0] == pytest.approx(v["iv"]["estimate"])
    assert v["ar_grid"]["confidence_sets"][-1][-1] == [[None, None]]
    assert v["iv"]["ar_set"][0][0] < 0
    assert v["benchmarks"]["exper"]["formal"]["r2_exposure"] > 0
    assert robustness(100, 4)["rv_qa"] == robustness(100, 4)["extreme_alpha"]
    assert robustness(1e12, 100)["rv_q"] > 0.999999


def test_rejections_and_no_controls():
    frame = pd.read_csv(DATA / "mroz.csv")
    frame["copy"] = frame.educ * 2
    with pytest.raises(ValueError, match="absorbed"):
        prepare(frame, "lwage", "educ", ["copy"])
    a = prepare(frame, "lwage", "educ")
    assert not analyze(a)["oster"]["roots"]
    for options in [dict(method="CRV2"), dict(method="HAC", lags=500), dict(rmax=0.001), dict(alpha=0)]:
        with pytest.raises(ValueError):
            analyze(a, **options)


def test_iv_first_stage_cap_and_r_reference(tmp_path):
    a = make("mroz")
    a.y = a.z + 0.01 * a.y
    v = analyze(a, q=1.2)
    assert v["iv"]["rv_q"] == v["iv"]["fs_sensitivity"]["rv_q"]
    src = tmp_path / "case.bin"
    src.write_bytes(a.pack(q=1.2))
    dest = tmp_path / "out.bin"
    subprocess.run(["build/silicon_sensemakr", src, dest], check=True)
    native = load_output_bin(dest)
    r = subprocess.check_output(
        [
            "Rscript",
            "--vanilla",
            "-e",
            """
      .libPaths(c("build/rlib",.libPaths()))
      library(iv.sensemakr)
      a <- na.omit(read.csv("data/mroz.csv")[,c("lwage","educ","fatheduc","exper","expersq")])
      mod <- iv_fit(a$fatheduc+0.01*a$lwage,a$educ,a$fatheduc,as.matrix(a[,4:5]))
      cat(sprintf("%.17g",rv(mod,q=1.2)))""",
        ]
    )
    assert abs(native["iv_rv_qa"] - float(r)) < 1e-10


def test_joint_scenario_and_block_benchmark():
    a = make("mroz")
    original = analyze(a)
    result = analyze(a, direct_effect=0.01, groups=[["exper", "expersq"]], grid=4)
    assert original["ols"] == result["ols"]
    assert result["iv"]["estimate"] == pytest.approx(
        original["iv"]["estimate"] - 0.01 / original["iv"]["first_stage"]
    )
    joint = result["benchmarks"]["exper + expersq"]
    assert joint["partial_exposure"] == pytest.approx(
        1 - np.var(a.d - a.x @ np.linalg.lstsq(a.x, a.d, rcond=None)[0]) / np.var(a.d)
    )
    a.y = a.y - 0.01 * a.z
    ref = analyze(a, grid=4)
    np.testing.assert_allclose(result["ar_grid"]["t"], ref["ar_grid"]["t"], atol=1e-12)


def test_zero_first_stage():
    frame = pd.DataFrame(dict(y=[5, 0, 1, 3, 6, 0, 1, 2], d=[0, 0, 1, 1] * 2, z=[0, 1, 0, 1] * 2))
    report = analyze(prepare(frame, "y", "d", z="z"))
    assert report["iv"]["estimate"] is None
    assert report["iv"]["ar_set"][0][0] is None
