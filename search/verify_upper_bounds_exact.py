#!/usr/bin/env python3
"""search/verify_upper_bounds_exact.py: elementary 20-line Jensen-inequality verifier
for the sparse dual upper-bound witnesses stored in record/upper_bounds_summary.json.

Requires zero optimization: evaluates check.hertz_total at the explicit witness points
(x_j, y*, z*), verifies weights w_j >= 0 summing to 1, and checks
    lambda_SD(mu) <= 1 / sqrt(sum_j w_j ||p_j||^2 - ||Pi_S(sum_j w_j p_j)||^2).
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


def verify_witness(mu: float, nu: float, y_star: float, z_star: float, witness: list[dict], surface: bool) -> float:
    e_xx = np.array([0.5, -1.0 / (2.0 * math.sqrt(3.0)), 0.0, 0.0, 0.0])
    e_yy = np.array([-0.5, -1.0 / (2.0 * math.sqrt(3.0)), 0.0, 0.0, 0.0])
    e_xy = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    B = np.vstack([e_xx, e_yy, e_xy]) if surface else np.eye(5)
    Q, _ = np.linalg.qr(B.T)

    ws = np.array([float(item["weight"]) for item in witness], dtype=np.float64)
    assert np.all(ws >= 0.0) and abs(float(np.sum(ws)) - 1.0) < 1e-6
    ws /= float(np.sum(ws))

    pts = np.zeros((len(witness), 5), dtype=np.float64)
    for i, item in enumerate(witness):
        if item["x"] is not None:
            pts[i] = check.stress_to_dev5(check.hertz_total(float(item["x"]), y_star, z_star, mu=mu, nu=nu))

    mean_p = ws @ pts
    proj_mean = Q @ (Q.T @ mean_p)
    R2 = float(np.sum(ws * np.sum(pts * pts, axis=1)) - np.dot(proj_mean, proj_mean))
    return 1.0 / math.sqrt(R2)


def main():
    rows = json.loads((ROOT / "record" / "upper_bounds_summary.json").read_text(encoding="utf-8"))
    for row in rows:
        mu, nu = row["mu"], row["nu"]
        ub_s = verify_witness(mu, nu, row["ub_surface_y"], 0.0, row["ub_surface_witness"], surface=True)
        ub_sub = verify_witness(mu, nu, 0.0, row["ub_subsurface_z"], row["ub_subsurface_witness"], surface=False)
        assert abs(ub_s - row["ub_surface_alt"]) < 1e-5, f"surface mismatch at mu={mu}: {ub_s} vs {row['ub_surface_alt']}"
        assert abs(ub_sub - row["ub_subsurface_alt"]) < 1e-5, f"sub mismatch at mu={mu}: {ub_sub} vs {row['ub_subsurface_alt']}"
        print(f"VERIFIED mu={mu:.2f}: UB_surf <= {ub_s:.6f} ({len(row['ub_surface_witness'])} pts), UB_sub <= {ub_sub:.6f} ({len(row['ub_subsurface_witness'])} pts)")
    print("ALL JENSEN-DUAL UPPER BOUND WITNESSES INDEPENDENTLY VERIFIED")


if __name__ == "__main__":
    main()
