#!/usr/bin/env python3
"""search/upper_bounds.py: rigorous, certificate-backed upper bounds on the 3D circular Hertzian
rolling-sliding elastic shakedown limit (von Mises, nu = 0.3) across mu in [0.00, 0.50].

For every mu, computes:
  1. Elastic first-yield limit lambda_e (zero residual stress).
  2. Dual-certified surface alternating-plasticity upper bound lambda_surf (at z = 0, enforcing
     exact traction-free boundary conditions rho_zz = rho_xz = rho_yz = 0).
  3. Dual-certified subsurface alternating-plasticity upper bound lambda_sub (at y = 0, z > 0).
  4. Orthogonal-shear half-range upper bound 1 / max_{x, z} |Delta tau_xz / 2| (y = 0).
  5. Classical Ponter-Hearle-Johnson (1985) surface-shear limit 1 / mu.

Rigorous dual certificate over the full weak finite-energy-per-unit-length class A
(pure Jensen inequality, zero spatial discretization error):
  Fix a single material point (y*, z*) and a finite set of contact positions x_1, ..., x_m
  (including x = inf -> p = 0) with nonnegative weights w_j summing to 1. Let p_j = dev5(sigma^el(x_j, y*, z*)),
  and let Pi_S be the orthogonal projector onto the admissible residual-stress subspace S at (y*, z*)
  (S = span{rho_xx, rho_yy, rho_xy} at z* = 0; S = R^5 for z* > 0). For every rho in A
  (L^2(Sigma; R^{3x3}_sym) with weak div_{y,z}(rho) = 0 and weak traction-free BC on z = 0):
    - If z* > 0, averaging rho over shrinking balls B_eps(y*, z*) subset Sigma plus continuity of
      sigma^el and convexity of sqrt(J_2) gives an averaged vector r_eps in R^5 obeying the yield bound
      to o(1).
    - If z* = 0, averaging rho against a thin-strip mollifier eta_eps(y - y*) * chi_delta(z) with
      delta = eps^4 -> 0 and testing the weak equilibrium/BC identity with
      v(y, z) = eta_eps(y - y*) * int_z^inf chi_delta(s) ds in C_c^inf(bar{Sigma}) gives
      |(bar_rho_eps)_{iz}| <= ||rho_{iy}||_{L^2(Sigma)} * ||eta'_eps||_{L^2} * delta^{1/2} = O(eps^{1/2}) -> 0
      for i in {x, y, z}, so (I - Pi_S) r_eps -> 0.
  Hence for every r in S:
      max_j ||p_j + r||_2^2 >= sum_j w_j ||p_j + r||_2^2
                            >= sum_j w_j ||p_j||_2^2 - ||Pi_S(sum_j w_j p_j)||_2^2 =: R_dual^2,
  and passing to eps -> 0 proves lambda_SD(mu) <= 1 / R_dual rigorously over the full weak class A.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import check  # noqa: E402


def _meb_dual_certificate(pts: np.ndarray, x_labels: list[float | None], B: np.ndarray, n_iter: int = 400) -> dict:
    """Compute exact minimum enclosing ball in span(B) AND extract the rigorous Jensen dual
    weights w_j >= 0, sum w_j = 1 proving R_dual <= R_MEB <= R_primal."""
    P = np.vstack([pts, np.zeros((1, 5))])
    labels = list(x_labels) + [None]
    M = P.shape[0]
    Q, _ = np.linalg.qr(np.asarray(B, float).T)  # (5, K) orthonormal columns
    PB = P @ Q                                   # (M, K)
    P_norm2 = np.sum(P * P, axis=1)
    P_perp2 = P_norm2 - np.sum(PB * PB, axis=1)

    w = np.zeros(M, dtype=np.float64)
    idx0 = int(np.argmax(P_norm2))
    w[idx0] = 1.0
    mu_b = PB[idx0].copy()
    e_mean = float(P_norm2[idx0])

    # Away-step Frank-Wolfe on the dual simplex -> converges to < 1e-13 primal-dual gap!
    for _ in range(n_iter):
        diff = PB - mu_b[None, :]
        dists2 = P_perp2 + np.sum(diff * diff, axis=1)
        i_fw = int(np.argmax(dists2))
        primal = float(dists2[i_fw])
        dual = e_mean - float(np.dot(mu_b, mu_b))
        if primal - dual < 1e-13 * max(1.0, primal):
            break
        # Away step candidate among active vertices (w > 0):
        active = np.where(w > 1e-15)[0]
        i_aw = int(active[np.argmin(dists2[active])])
        d_fw = PB[i_fw] - mu_b
        d_aw = mu_b - PB[i_aw]
        gap_fw = primal - dual
        gap_aw = dual - float(dists2[i_aw])
        if gap_fw >= gap_aw or len(active) <= 1:
            dd = float(np.dot(d_fw, d_fw))
            if dd < 1e-18:
                break
            alpha = min(1.0, max(0.0, gap_fw / (2.0 * dd)))
            w *= (1.0 - alpha)
            w[i_fw] += alpha
            mu_b = mu_b + alpha * d_fw
            e_mean = (1.0 - alpha) * e_mean + alpha * float(P_norm2[i_fw])
        else:
            dd = float(np.dot(d_aw, d_aw))
            if dd < 1e-18:
                break
            alpha_max = float(w[i_aw] / (1.0 - w[i_aw]))
            alpha = min(alpha_max, max(0.0, gap_aw / (2.0 * dd)))
            w *= (1.0 + alpha)
            w[i_aw] = max(0.0, w[i_aw] - alpha)
            w /= float(np.sum(w))
            mu_b = w @ PB
            e_mean = float(w @ P_norm2)

    # Recompute dual value directly from sparse active weights (independent verification!):
    active = np.where(w > 1e-10)[0]
    w_act = w[active] / float(np.sum(w[active]))
    P_act = P[active]
    mean_P = w_act @ P_act
    proj_mean = Q @ (Q.T @ mean_P)
    R2_dual = float(np.sum(w_act * np.sum(P_act * P_act, axis=1)) - np.dot(proj_mean, proj_mean))
    R_dual = math.sqrt(max(0.0, R2_dual))
    witness = [
        {"x": None if labels[int(i)] is None else float(labels[int(i)]), "weight": float(wj)}
        for i, wj in zip(active, w_act)
    ]
    return {"R_dual": R_dual, "lambda_ub": 1.0 / R_dual, "witness": witness}


def compute_rigorous_bounds(mu: float, nu: float = 0.3) -> dict:
    e_xx = np.array([0.5, -1.0 / (2.0 * math.sqrt(3.0)), 0.0, 0.0, 0.0])
    e_yy = np.array([-0.5, -1.0 / (2.0 * math.sqrt(3.0)), 0.0, 0.0, 0.0])
    e_xy = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    B_surf = np.vstack([e_xx, e_yy, e_xy])
    B_5D = np.eye(5)

    # 1. Surface z = 0 (exact traction-free BCs):
    ys = np.linspace(0.0, 1.05, 43)
    best_surf = None
    best_surf_y = 0.0
    for yv in ys:
        rim = math.sqrt(max(0.0, 1.0 - yv * yv))
        xs = np.unique(np.concatenate([np.linspace(-2.5, 2.5, 201), [-rim, rim, -1.0, 0.0, 1.0]]))
        dev = check.stress_to_dev5(check.hertz_total(xs, np.full_like(xs, yv), np.zeros_like(xs), mu=mu, nu=nu))
        cert = _meb_dual_certificate(dev, list(xs), B_surf)
        if best_surf is None or cert["lambda_ub"] < best_surf["lambda_ub"]:
            best_surf = cert
            best_surf_y = float(yv)

    # 2. Subsurface y = 0, z > 0:
    zs = np.unique(np.concatenate([[0.01, 0.02, 0.04, 0.07], np.linspace(0.10, 0.60, 51)]))
    xs = np.unique(np.concatenate([np.linspace(-2.5, 2.5, 201), [-1.0, 0.0, 1.0]]))
    best_sub = None
    best_sub_z = 0.0
    max_half_txz = 0.0
    for zv in zs:
        sig = check.hertz_total(xs, np.zeros_like(xs), np.full_like(xs, zv), mu=mu, nu=nu)
        ht = 0.5 * float(np.max(sig[:, 4]) - np.min(sig[:, 4]))
        if ht > max_half_txz:
            max_half_txz = ht
        dev = check.stress_to_dev5(sig)
        cert = _meb_dual_certificate(dev, list(xs), B_5D)
        if best_sub is None or cert["lambda_ub"] < best_sub["lambda_ub"]:
            best_sub = cert
            best_sub_z = float(zv)

    el = check.evaluate_certificate(
        {"id": "tmp", "mu": mu, "nu": nu, "control": True, "record_lambda": None, "record_cutoff": None, "upper_bound_ref": None},
        [],
        log=None,
    )
    ub_min = min(best_surf["lambda_ub"], best_sub["lambda_ub"])
    return {
        "mu": mu,
        "nu": nu,
        "lambda_elastic": round(el["lambda_raw"], 6),
        "ub_rigorous_min": round(ub_min, 6),
        "ub_surface_alt": round(best_surf["lambda_ub"], 6),
        "ub_surface_y": round(best_surf_y, 4),
        "ub_surface_witness": best_surf["witness"],
        "ub_subsurface_alt": round(best_sub["lambda_ub"], 6),
        "ub_subsurface_z": round(best_sub_z, 4),
        "ub_subsurface_witness": best_sub["witness"],
        "ub_ortho_shear": round(1.0 / max_half_txz, 6),
        "ub_1_over_mu": round(1.0 / mu, 6) if mu > 0 else None,
    }


def main():
    rows = []
    for mu in (0.00, 0.10, 0.15, 0.18, 0.20, 0.22, 0.25, 0.30, 0.40, 0.50):
        row = compute_rigorous_bounds(mu)
        rows.append(row)
        print(
            f"mu={mu:.2f} | lam_e={row['lambda_elastic']:.5f} | "
            f"UB_surf={row['ub_surface_alt']:.5f} (y={row['ub_surface_y']:.2f}) | "
            f"UB_sub={row['ub_subsurface_alt']:.5f} (z={row['ub_subsurface_z']:.2f}) | "
            f"UB_min={row['ub_rigorous_min']:.5f} | 1/mu={row['ub_1_over_mu']}"
        )
    out = ROOT / "record" / "upper_bounds_summary.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
