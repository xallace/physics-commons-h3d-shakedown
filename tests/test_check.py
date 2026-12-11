#!/usr/bin/env python3
"""tests/test_check.py: comprehensive physics, equilibrium, anti-gaming, schema, and
pinned-verdict regression test suite for check.py.

Run with: python3 -I tests/test_check.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import check  # noqa: E402


def _boussinesq_cerruti_quad(x: float, y: float, z: float, nu: float = 0.3, n_rho: int = 80, n_phi: int = 120):
    """Independent 2D Gauss-Legendre Boussinesq (normal) and Cerruti (tangential) disk integral."""
    t_nodes, t_w = np.polynomial.legendre.leggauss(n_rho)
    t = 0.25 * math.pi * (t_nodes + 1.0)
    wt = 0.25 * math.pi * t_w
    phi_nodes = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    T, P = np.meshgrid(t, phi_nodes, indexing="ij")
    W = np.outer(wt, np.full(n_phi, 2.0 * math.pi / n_phi)) * np.sin(T) * (np.cos(T) ** 2)
    rho = np.sin(T)
    dx = x - rho * np.cos(P)
    dy = y - rho * np.sin(P)
    R2 = dx * dx + dy * dy + z * z
    R = np.sqrt(R2)
    R3 = R2 * R
    R5 = R3 * R2
    Rpz = R + z
    Rpz2 = Rpz * Rpz
    cB = 1.0 / (2.0 * math.pi)

    fac = (1.0 - 2.0 * nu) * (2.0 * R + z) / (R3 * Rpz2) - 3.0 * z / R5
    s_tt = (1.0 - 2.0 * nu) * (z / R3 - 1.0 / (R * Rpz))
    N = np.array([
        np.sum(W * cB * (s_tt + fac * dx * dx)),
        np.sum(W * cB * (s_tt + fac * dy * dy)),
        np.sum(W * (-3.0 * cB * (z ** 3) / R5)),
        np.sum(W * cB * (fac * dx * dy)),
        np.sum(W * (-3.0 * cB * dx * z * z / R5)),
        np.sum(W * (-3.0 * cB * dy * z * z / R5)),
    ])
    T_s = np.array([
        np.sum(W * (-cB * (dx / R3) * (3.0 * dx * dx / R2 - (1.0 - 2.0 * nu) / Rpz2 * (R2 - dy * dy - 2.0 * R * dy * dy / Rpz)))),
        np.sum(W * (-cB * (dx / R3) * (3.0 * dy * dy / R2 - (1.0 - 2.0 * nu) / Rpz2 * (3.0 * R2 - dx * dx - 2.0 * R * dx * dx / Rpz)))),
        np.sum(W * (-3.0 * cB * dx * z * z / R5)),
        np.sum(W * (-cB * (dy / R3) * (3.0 * dx * dx / R2 + (1.0 - 2.0 * nu) / Rpz2 * (R2 - dx * dx - 2.0 * R * dx * dx / Rpz)))),
        np.sum(W * (-3.0 * cB * dx * dx * z / R5)),
        np.sum(W * (-3.0 * cB * dx * dy * z / R5)),
    ])
    return N, T_s


def test_01_boussinesq_cerruti_agreement():
    pts = [(0.4, 0.3, 0.5), (0.8, 0.0, 0.4), (0.0, 0.6, 0.3), (1.3, 0.2, 0.25), (0.0, 0.0, 0.48)]
    for pt in pts:
        Nq, Tq = _boussinesq_cerruti_quad(*pt, nu=0.3)
        Na = check.hertz_normal_exact(*pt, nu=0.3)
        Ta = check.hertz_tangential_exact(*pt, nu=0.3)
        err_n = float(np.max(np.abs(Na - Nq)))
        err_t = float(np.max(np.abs(Ta - Tq)))
        assert err_n < 1e-13, f"Normal mismatch at {pt}: {err_n}"
        assert err_t < 1e-13, f"Tangential mismatch at {pt}: {err_t}"


def test_02_exact_surface_and_rim():
    nu = 0.3
    # Inside contact disk (r < 1): Hamilton (1983) exact surface values
    for x, y in [(0.0, 0.0), (0.5, 0.0), (0.3, 0.4), (-1.0, 0.0), (0.6, 0.8)]:
        r2 = x * x + y * y
        p = math.sqrt(max(0.0, 1.0 - r2))
        N = check.hertz_normal_exact(x, y, 0.0, nu=nu)
        T = check.hertz_tangential_exact(x, y, 0.0, nu=nu)
        assert abs(N[2] - (-p)) < 1e-14
        assert abs(N[4]) < 1e-14 and abs(N[5]) < 1e-14
        assert abs(T[0] - (-math.pi * (4.0 + nu) * x / 8.0)) < 1e-14
        assert abs(T[1] - (-math.pi * (3.0 * nu) * x / 8.0)) < 1e-14
        assert abs(T[2]) < 1e-14
        assert abs(T[3] - (-math.pi * (2.0 - nu) * y / 8.0)) < 1e-14
        assert abs(T[4] - (-p)) < 1e-14
        assert abs(T[5]) < 1e-14
    # Outside contact disk (r > 1): traction-free surface
    for x, y in [(1.5, 0.0), (1.1, 0.9)]:
        N = check.hertz_normal_exact(x, y, 0.0, nu=nu)
        T = check.hertz_tangential_exact(x, y, 0.0, nu=nu)
        assert abs(N[2]) < 1e-14 and abs(N[4]) < 1e-14 and abs(N[5]) < 1e-14
        assert abs(T[2]) < 1e-14 and abs(T[4]) < 1e-14 and abs(T[5]) < 1e-14


def test_03_elastic_equilibrium():
    h = 1e-6
    x0, y0, z0 = 0.45, 0.32, 0.41
    for fn in (check.hertz_normal_exact, check.hertz_tangential_exact):
        sx = (fn(x0 + h, y0, z0) - fn(x0 - h, y0, z0)) / (2 * h)
        sy = (fn(x0, y0 + h, z0) - fn(x0, y0 - h, z0)) / (2 * h)
        sz = (fn(x0, y0, z0 + h) - fn(x0, y0, z0 - h)) / (2 * h)
        div = [sx[0] + sy[3] + sz[4], sx[3] + sy[1] + sz[5], sx[4] + sy[5] + sz[2]]
        assert max(abs(d) for d in div) < 1e-9, f"div(sigma^el)={div}"


def test_04_residual_equilibrium_bc_and_parity():
    modes = [
        {"kind": "rxx", "p": 2, "q": 1, "y0": 0.4, "z0": 0.25, "alpha": 1.7, "beta1": 1.1, "beta2": 2.2, "coeff": -0.7},
        {"kind": "phi", "p": 1, "q": 2, "y0": 0.6, "z0": 0.15, "alpha": 2.3, "beta1": 0.8, "beta2": 1.9, "coeff": 0.9},
        {"kind": "psi", "p": 2, "q": 1, "y0": 0.3, "z0": 0.30, "alpha": 1.4, "beta1": 1.5, "beta2": 0.9, "coeff": -0.5},
    ]
    h = 1e-6
    for y0, z0 in [(0.53, 0.37), (0.0, 0.28), (1.12, 0.08)]:
        ry = (check.eval_residual_stress6(y0 + h, z0, modes) - check.eval_residual_stress6(y0 - h, z0, modes)) / (2 * h)
        rz = (check.eval_residual_stress6(y0, z0 + h, modes) - check.eval_residual_stress6(y0, z0 - h, modes)) / (2 * h)
        assert abs(ry[3] + rz[4]) < 1e-7, f"div_x={ry[3] + rz[4]}"
        assert abs(ry[1] + rz[5]) < 1e-7, f"div_y={ry[1] + rz[5]}"
        assert abs(ry[5] + rz[2]) < 1e-7, f"div_z={ry[5] + rz[2]}"
    # Exact traction-free surface at z = 0:
    ys = np.linspace(-2.0, 2.0, 41)
    rz0 = check.eval_residual_stress6(ys, np.zeros_like(ys), modes)
    assert float(np.max(np.abs(rz0[:, [2, 4, 5]]))) == 0.0
    # Exact y-parity:
    rp = check.eval_residual_stress6(0.67, 0.31, modes)
    rm = check.eval_residual_stress6(-0.67, 0.31, modes)
    for i in (0, 1, 2, 4):  # even: xx, yy, zz, xz
        assert abs(rp[i] - rm[i]) < 1e-14
    for i in (3, 5):        # odd: xy, yz
        assert abs(rp[i] + rm[i]) < 1e-14


def test_05_isometric_dev5_equals_J2():
    rng = np.random.default_rng(42)
    S = rng.normal(size=(50, 6))
    d = check.stress_to_dev5(S)
    j2_d = np.sum(d * d, axis=-1)
    j2_ref = (
        ((S[:, 0] - S[:, 1]) ** 2 + (S[:, 1] - S[:, 2]) ** 2 + (S[:, 2] - S[:, 0]) ** 2) / 6.0
        + S[:, 3] ** 2 + S[:, 4] ** 2 + S[:, 5] ** 2
    )
    assert float(np.max(np.abs(j2_d - j2_ref))) < 1e-13


def test_06_adversarial_between_grid_spike_caught():
    """Place a sharp Gaussian spike centered between Stage-1 grid nodes (y=0.14, z=0.125)
    and verify that Stage 2 + Stage 3 catch it."""
    spike_mode = [{
        "kind": "rxx", "p": 0, "q": 0, "y0": 0.14, "z0": 0.125,
        "alpha": 95.0, "beta1": 0.0, "beta2": 95.0, "coeff": 1.2,
    }]
    res = check.evaluate_certificate(check.INSTANCES["H3D-SD-mu020"], spike_mode, log=None)
    assert res["stage3_refined_lambda"] < res["stage1_grid_lambda"] - 0.05, (
        f"Adversarial spike not caught: s1={res['stage1_grid_lambda']}, s3={res['stage3_refined_lambda']}"
    )


def test_07_unloaded_yield_caught():
    """Large residual stress must be caught by unloaded x -> inf check."""
    huge = [{
        "kind": "rxx", "p": 0, "q": 0, "y0": 0.0, "z0": 0.5,
        "alpha": 1.0, "beta1": 0.0, "beta2": 2.0, "coeff": 3.0,
    }]
    res = check.evaluate_certificate(check.INSTANCES["H3D-SD-mu020"], huge, log=None)
    # sqrt(J2(rxx=3)) = 3/sqrt(3) = sqrt(3) -> lambda <= 1/sqrt(3) ~ 0.57735
    assert res["lambda_pinned"] <= 0.58, f"Unloaded yield not caught: {res['lambda_pinned']}"


def test_08_schema_rejection():
    bad_cases = [
        {"schema_version": "wrong", "instance": "H3D-SD-mu020", "modes": []},
        {"schema_version": "h3d-sd-v1", "instance": "H3D-SD-unknown", "modes": []},
        {"schema_version": "h3d-sd-v1", "instance": "H3D-SD-mu020", "modes": [], "extra": 1},
        {"schema_version": "h3d-sd-v1", "instance": "H3D-SD-mu020", "modes": [
            {"kind": "rxx", "p": True, "q": 0, "y0": 0.0, "z0": 0.0, "alpha": 1.0, "beta1": 1.0, "beta2": 0.0, "coeff": 1.0}
        ]},
        {"schema_version": "h3d-sd-v1", "instance": "H3D-SD-mu020", "modes": [
            {"kind": "rxx", "p": 0, "q": 0, "y0": 0.0, "z0": 0.0, "alpha": 1.0, "beta1": 0.01, "beta2": 0.01, "coeff": 1.0}
        ]},
        {"schema_version": "h3d-sd-v1", "instance": "H3D-SD-mu020", "modes": [
            {"kind": "bad", "p": 0, "q": 0, "y0": 0.0, "z0": 0.0, "alpha": 1.0, "beta1": 1.0, "beta2": 0.0, "coeff": 1.0}
        ]},
        {"schema_version": "h3d-sd-v1", "instance": "H3D-SD-mu020", "modes": [
            {"kind": "rxx", "p": 0, "q": 0, "y0": 5.0, "z0": 0.0, "alpha": 1.0, "beta1": 1.0, "beta2": 0.0, "coeff": 1.0}
        ]},
    ]
    with tempfile.TemporaryDirectory() as td:
        for idx, obj in enumerate(bad_cases):
            p = Path(td) / f"bad_{idx}.json"
            p.write_text(json.dumps(obj), encoding="utf-8")
            try:
                check.load_submission(str(p))
                raise AssertionError(f"Bad case {idx} unexpectedly accepted")
            except check.Invalid:
                pass


def test_09_pinned_baselines_and_records():
    # Pure-rolling control must recover classic Ponter-Hearle-Johnson (1985) limit (> 4.67):
    ctrl_path = ROOT / "baseline" / "control_mu000.json"
    if ctrl_path.exists():
        sub, _ = check.load_submission(str(ctrl_path))
        v_ctrl = check.evaluate_certificate(check.INSTANCES[sub["instance"]], sub["modes"], log=None)
        assert 4.670 <= v_ctrl["lambda_pinned"] <= 4.677, f"mu=0 control out of range: {v_ctrl['lambda_pinned']}"

    # Monotonic hierarchy: elastic < rxx_only < no_psi < record < upper_bound_ref
    for inst_id, tag in [("H3D-SD-mu020", "mu020"), ("H3D-SD-mu022", "mu022")]:
        paths = [
            ROOT / "baseline" / f"elastic_zero_{tag}.json",
            ROOT / "baseline" / f"rxx_only_{tag}.json",
            ROOT / "baseline" / f"no_psi_{tag}.json",
            ROOT / "record" / f"record_{tag}.json",
        ]
        if not all(p.exists() for p in paths):
            continue
        lams = []
        for p in paths:
            sub, _ = check.load_submission(str(p))
            v = check.evaluate_certificate(check.INSTANCES[sub["instance"]], sub["modes"], log=None)
            assert v["surface_bc_residual"] == 0.0
            lams.append(v["lambda_pinned"])
        ub = check.INSTANCES[inst_id]["upper_bound_ref"]
        assert lams[0] < lams[1] < lams[2] < lams[3] < ub, f"Hierarchy failed for {inst_id}: {lams} vs UB {ub}"

        # Replay record via CLI python -I and verify bit-identical lambda_pinned against saved verdict:
        v_path = ROOT / "record" / f"verdict_{tag}.json"
        if v_path.exists():
            saved = json.loads(v_path.read_text(encoding="utf-8"))
            out = subprocess.check_output(
                [sys.executable, "-I", str(ROOT / "check.py"), str(paths[-1]), "--quiet"],
                text=True,
            ).strip().splitlines()[-1]
            live = json.loads(out)
            assert live["valid"] is True
            assert live["lambda_pinned"] == saved["lambda_pinned"], (
                f"Verdict drift for {inst_id}: live={live['lambda_pinned']} vs saved={saved['lambda_pinned']}"
            )
            assert live["new_record"] is False, "Record submission itself must not trigger new_record=True"


def main():
    tests = [
        test_01_boussinesq_cerruti_agreement,
        test_02_exact_surface_and_rim,
        test_03_elastic_equilibrium,
        test_04_residual_equilibrium_bc_and_parity,
        test_05_isometric_dev5_equals_J2,
        test_06_adversarial_between_grid_spike_caught,
        test_07_unloaded_yield_caught,
        test_08_schema_rejection,
        test_09_pinned_baselines_and_records,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} TESTS PASSED")


if __name__ == "__main__":
    main()
