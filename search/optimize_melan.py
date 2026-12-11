#!/usr/bin/env python3
"""search/optimize_melan.py: reproducible generator for baseline and record Melan
certificates for H3D-SD-mu000 (control), H3D-SD-mu020, and H3D-SD-mu022.

Uses smooth log-sum-exp L-BFGS-B continuation + active-set adversarial point enrichment
(incorporating any peak discovered by check.py's Stage 2/3 into the training set and
re-optimizing) so every exported certificate is well-conditioned and verified end-to-end
by check.py.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import check  # noqa: E402


def _eval_basis_dev5(Y: np.ndarray, Z: np.ndarray, mode_specs: list[dict]) -> np.ndarray:
    """Evaluate unit-coeff dev5 tensor (K, ..., 5) for a list of mode specs."""
    out = []
    for sp in mode_specs:
        m = dict(sp)
        m["coeff"] = 1.0
        sig6 = check.eval_residual_stress6(Y, Z, [m])
        out.append(check.stress_to_dev5(sig6))
    return np.stack(out, axis=0)


def build_mode_specs(kinds: tuple[str, ...], alphas=(0.55, 1.8, 5.2), betas1=(1.4, 4.2, 11.5), deg_p=2, deg_q=2) -> list[dict]:
    specs = []
    for a in alphas:
        for b1 in betas1:
            for p in range(deg_p + 1):
                for q in range(deg_q + 1):
                    for kind in kinds:
                        specs.append({
                            "kind": kind,
                            "p": p,
                            "q": q,
                            "y0": 0.0,
                            "z0": 0.0,
                            "alpha": float(a),
                            "beta1": float(b1),
                            "beta2": 0.0,
                        })
    return specs


def optimize_certificate(
    inst_id: str,
    mode_specs: list[dict],
    comment: str,
    n_enrichment_rounds: int = 3,
    l2_reg: float = 1e-10,
) -> tuple[dict, dict]:
    inst = check.INSTANCES[inst_id]
    mu, nu = inst["mu"], inst["nu"]
    K = len(mode_specs)

    # Initial structured collocation grid (covering surface z=0, exact rim, subsurface, far field):
    y_opt = np.array([
        0.0, 0.06, 0.12, 0.20, 0.28, 0.36, 0.44, 0.52, 0.60, 0.68,
        0.76, 0.84, 0.90, 0.96, 1.00, 1.08, 1.20, 1.40, 1.75, 2.30, 3.20, 4.80,
    ])
    z_opt = np.array([
        0.0, 0.012, 0.030, 0.060, 0.10, 0.15, 0.21, 0.27, 0.33, 0.39,
        0.46, 0.56, 0.70, 0.90, 1.25, 1.85, 2.80, 4.50,
    ])
    rim_x = [math.sqrt(max(0.0, 1.0 - y * y)) for y in y_opt if y <= 1.0]
    x_opt = np.unique(np.concatenate([
        np.linspace(-2.8, -1.1, 8),
        np.linspace(-1.0, 1.0, 41),
        np.linspace(1.1, 2.8, 8),
        rim_x, [-r for r in rim_x],
    ]))

    Yo, Zo = np.meshgrid(y_opt, z_opt, indexing="ij")
    B_grid = _eval_basis_dev5(Yo, Zo, mode_specs)  # (K, Ny, Nz, 5)
    scales = np.maximum(1e-12, np.sqrt(np.max(np.sum(B_grid * B_grid, axis=-1), axis=(1, 2))))
    B_grid = B_grid / scales[:, None, None, None]

    Ny, Nz = len(y_opt), len(z_opt)
    B_mat = B_grid.reshape(K, Ny * Nz * 5)

    # Precompute elastic stresses on main opt grid (+ zero slice for x = inf):
    Xo, Yo3, Zo3 = np.meshgrid(x_opt, y_opt, z_opt, indexing="ij")
    dev_grid = check.stress_to_dev5(check.hertz_total(Xo, Yo3, Zo3, mu=mu, nu=nu))
    dev_grid = np.concatenate([dev_grid, np.zeros((1, Ny, Nz, 5))], axis=0)
    D_flat = dev_grid.reshape(dev_grid.shape[0], Ny * Nz, 5)

    # Extra adversarial points accumulated across enrichment rounds: list of (x_or_None, y, z)
    extra_pts: list[tuple[float | None, float, float]] = []
    # Pre-seed dense contact rim at z = 0 (37 angles on trailing & leading rim):
    for th in np.linspace(0.0, math.pi, 37):
        extra_pts.append((math.cos(th), math.sin(th), 0.0))

    c = np.zeros(K, dtype=np.float64)
    best_verdict = None
    best_sub = None

    for rnd in range(n_enrichment_rounds + 1):
        # Build extra-point arrays (M_ex, 5) and B_ex (K, M_ex, 5):
        if extra_pts:
            y_ex = np.array([p[1] for p in extra_pts], dtype=np.float64)
            z_ex = np.array([p[2] for p in extra_pts], dtype=np.float64)
            B_ex = _eval_basis_dev5(y_ex, z_ex, mode_specs) / scales[:, None, None]  # (K, Mex, 5)
            D_ex = np.zeros((len(extra_pts), 5), dtype=np.float64)
            for i, (xv, yv, zv) in enumerate(extra_pts):
                if xv is not None and math.isfinite(xv):
                    D_ex[i] = check.stress_to_dev5(check.hertz_total(xv, yv, zv, mu=mu, nu=nu))
        else:
            B_ex = np.zeros((K, 0, 5))
            D_ex = np.zeros((0, 5))

        betas = [40.0, 200.0, 1000.0, 4500.0] if rnd == 0 else [600.0, 2500.0, 8000.0]
        for beta_lse in betas:
            def fg(c_vec: np.ndarray):
                r_g = (c_vec @ B_mat).reshape(Ny * Nz, 5)
                tot_g = D_flat + r_g[None, :, :]
                j2_g = np.sum(tot_g * tot_g, axis=-1)  # (Nx, Ny*Nz)

                if len(extra_pts) > 0:
                    r_e = np.einsum("k,kmd->md", c_vec, B_ex)
                    tot_e = D_ex + r_e
                    j2_e = np.sum(tot_e * tot_e, axis=-1)
                    m0 = max(float(np.max(j2_g)), float(np.max(j2_e)))
                    ex_g = np.exp(beta_lse * (j2_g - m0))
                    ex_e = np.exp(beta_lse * (j2_e - m0))
                    Zsum = float(np.sum(ex_g) + np.sum(ex_e))
                    w_g = ex_g / Zsum
                    w_e = ex_e / Zsum
                    g_rg = (2.0 * np.sum(w_g[:, :, None] * tot_g, axis=0)).reshape(Ny * Nz * 5)
                    g_c = B_mat @ g_rg + 2.0 * np.sum((w_e[:, None] * tot_e)[None, :, :] * B_ex, axis=(1, 2))
                else:
                    m0 = float(np.max(j2_g))
                    ex_g = np.exp(beta_lse * (j2_g - m0))
                    Zsum = float(np.sum(ex_g))
                    w_g = ex_g / Zsum
                    g_rg = (2.0 * np.sum(w_g[:, :, None] * tot_g, axis=0)).reshape(Ny * Nz * 5)
                    g_c = B_mat @ g_rg

                val = m0 + math.log(Zsum) / beta_lse + l2_reg * float(np.dot(c_vec, c_vec))
                g_c = g_c + 2.0 * l2_reg * c_vec
                return val, g_c

            res = minimize(fg, c, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-13, "gtol": 1e-9})
            c = res.x

        # Convert scaled coefficients back to exact JSON modes:
        modes_out = []
        for idx, sp in enumerate(mode_specs):
            raw_c = float(c[idx] / scales[idx])
            if abs(raw_c) > 0.0:
                m = dict(sp)
                m["coeff"] = round(raw_c, 12)
                modes_out.append(m)

        sub = {
            "schema_version": check.SCHEMA_VERSION,
            "instance": inst_id,
            "comment": comment,
            "modes": modes_out,
        }
        verdict = check.evaluate_certificate(inst, modes_out, log=None)
        print(
            f"  [{inst_id} | {len(modes_out)} modes | rnd {rnd}] "
            f"lambda_pinned={verdict['lambda_pinned']:.6f} "
            f"(s1={verdict['stage1_grid_lambda']:.6f}, s2={verdict['stage2_staggered_rim_lambda']:.6f}, "
            f"s3={verdict['stage3_refined_lambda']:.6f}) worst={verdict['worst_kind']}@{verdict['worst_point']}",
            flush=True,
        )
        if best_verdict is None or verdict["lambda_pinned"] > best_verdict["lambda_pinned"]:
            best_verdict = verdict
            best_sub = sub

        # Enrich with worst point discovered by check.py + nearby neighborhood:
        wp = verdict["worst_point"]
        if wp["y"] is not None and wp["z"] is not None:
            xv = wp["x"]
            yv, zv = float(wp["y"]), float(wp["z"])
            extra_pts.append((xv, yv, zv))
            # Also add slight offsets around the worst point so the optimizer flattens the local peak:
            for dy, dz in [(-0.02, 0.0), (0.02, 0.0), (0.0, 0.015), (0.0, -0.015)]:
                extra_pts.append((xv, max(0.0, yv + dy), max(0.0, zv + dz)))

    return best_sub, best_verdict


def save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def main():
    only_missing = "--only-missing" in sys.argv
    (ROOT / "baseline").mkdir(exist_ok=True)
    (ROOT / "record").mkdir(exist_ok=True)

    # 1. Elastic-limit baselines (empty modes):
    for inst_id, tag in [("H3D-SD-mu020", "mu020"), ("H3D-SD-mu022", "mu022")]:
        out_p = ROOT / "baseline" / f"elastic_zero_{tag}.json"
        if only_missing and out_p.exists():
            continue
        sub = {
            "schema_version": check.SCHEMA_VERSION,
            "instance": inst_id,
            "comment": f"Zero residual stress baseline (elastic first-yield limit for {inst_id}).",
            "modes": [],
        }
        save_json(out_p, sub)
        check.evaluate_certificate(check.INSTANCES[inst_id], [], log=print)

    # 2. 1D rho_xx-only Melan baselines:
    specs_rxx = build_mode_specs(("rxx",), alphas=(0.55, 1.8, 5.2), betas1=(1.4, 4.2, 11.5), deg_p=2, deg_q=2)
    for inst_id, tag in [("H3D-SD-mu020", "mu020"), ("H3D-SD-mu022", "mu022")]:
        out_p = ROOT / "baseline" / f"rxx_only_{tag}.json"
        if only_missing and out_p.exists():
            continue
        print(f"\n=== 1D rho_xx-only baseline: {inst_id} ===", flush=True)
        sub, _ = optimize_certificate(inst_id, specs_rxx, f"1D rho_xx-only Melan baseline for {inst_id}.", n_enrichment_rounds=1)
        save_json(out_p, sub)

    # 3. 2-potential (rho_xx + Airy Phi, NO Psi -> rho_xz = 0) baselines:
    specs_no_psi = build_mode_specs(("rxx", "phi"), alphas=(0.55, 1.8, 5.2), betas1=(1.4, 4.2, 11.5), deg_p=2, deg_q=2)
    for inst_id, tag in [("H3D-SD-mu020", "mu020"), ("H3D-SD-mu022", "mu022")]:
        out_p = ROOT / "baseline" / f"no_psi_{tag}.json"
        if only_missing and out_p.exists():
            continue
        print(f"\n=== 2-potential (rho_xx + Phi, no Psi) baseline: {inst_id} ===", flush=True)
        sub, _ = optimize_certificate(inst_id, specs_no_psi, f"2-potential (rho_xx + Phi, rho_xz=0) Melan baseline for {inst_id}.", n_enrichment_rounds=1)
        save_json(out_p, sub)

    # 4. Pure-rolling control (H3D-SD-mu000, 2-potential):
    ctrl_p = ROOT / "baseline" / "control_mu000.json"
    if not (only_missing and ctrl_p.exists()):
        print("\n=== Pure-rolling control: H3D-SD-mu000 ===", flush=True)
        sub_ctrl, _ = optimize_certificate(
            "H3D-SD-mu000",
            specs_no_psi,
            "Pure-rolling control (mu=0.00): recovers classic Ponter-Hearle-Johnson (1985) limit ~4.675 vs 4.6754.",
            n_enrichment_rounds=1,
        )
        save_json(ctrl_p, sub_ctrl)

    # 5. Full 3-potential (rho_xx + Phi + Psi) Record baselines for H3D-SD-mu020 and H3D-SD-mu022:
    specs_full = build_mode_specs(("rxx", "phi", "psi"), alphas=(0.55, 1.8, 5.2), betas1=(1.4, 4.2, 11.5), deg_p=2, deg_q=2)
    for inst_id, tag in [("H3D-SD-mu020", "mu020"), ("H3D-SD-mu022", "mu022")]:
        rec_p = ROOT / "record" / f"record_{tag}.json"
        if only_missing and rec_p.exists():
            continue
        print(f"\n=== Full 3-potential Record certificate: {inst_id} ===", flush=True)
        sub_rec, v_rec = optimize_certificate(
            inst_id,
            specs_full,
            f"3-potential (rho_xx, Airy Phi, stream Psi) self-equilibrated Melan record baseline for {inst_id} (K={len(specs_full)}).",
            n_enrichment_rounds=2,
        )
        save_json(rec_p, sub_rec)
        save_json(ROOT / "record" / f"verdict_{tag}.json", v_rec)


if __name__ == "__main__":
    main()
