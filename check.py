#!/usr/bin/env python3
"""check.py: deterministic Melan static-shakedown verifier for 3D circular Hertzian
rolling-sliding contact on an elastic-perfectly plastic von Mises half-space (nu = 0.3).

Exact continuum problem (dimensionless: contact radius a = 1, peak pressure p0 = 1, shear yield k = 1):
  Half-space z >= 0 (z inward), normal pressure p(r) = sqrt(1 - r^2) and sliding Coulomb traction
  q_x(r) = mu * p(r) on r = sqrt(x^2 + y^2) <= 1. The total elastic stress field
      sigma^el(x, y, z; mu, nu) = sigma^N(x, y, z; nu) + mu * sigma^T(x, y, z; nu)
  is evaluated in closed, pole-free form (Huber 1904; Hamilton & Goodman 1966; Hamilton 1983).

  Target static continuum supremum on the transverse half-plane Sigma = R_y x (0, inf)_z:
  Define the admissible class A of x-independent residual stress fields by
      A = { rho in L^2(Sigma; R^{3x3}_sym) :
            iint_Sigma (rho_{iy} d_y v_i + rho_{iz} d_z v_i) dy dz = 0  for all v in C_c^inf(bar{Sigma}; R^3) }.
  This combines:
    (1) finite elastic strain energy per unit track length (rho in L^2(Sigma) <=> E_perp(rho) < inf),
        which enforces mean-square transverse decay iint_{y^2+z^2>R^2} |rho|^2 dy dz -> 0 as R -> inf;
    (2) weak internal equilibrium div_{y,z}(rho) = 0 in D'(Sigma) (hence rho in H(div_{y,z}; Sigma));
    (3) weak traction-free surface boundary condition rho*e_z|_{z=0} = 0 in H^{-1/2}(R_y).
  The static continuum Melan supremum is
      lambda_SD(mu) = sup_{rho in A} [ess_sup_{(y,z) in Sigma} sup_{x in R u {inf}} sqrt(J_2(sigma^el(x, y, z) + rho(y, z)))]^{-1},
  where J_2(S) = 1/6 * ((S_xx - S_yy)^2 + (S_yy - S_zz)^2 + (S_zz - S_xx)^2) + S_xy^2 + S_xz^2 + S_yz^2,
  and x = inf (sigma^el = 0) enforces the unloaded yield bound ess_sup_Sigma sqrt(J_2(rho)) <= 1 / lambda.
  Every valid JSON certificate below belongs to A_smooth = A cap C^inf(bar{Sigma}) with exponential decay.

Certificate representation (pure JSON, identically self-equilibrated by construction):
  rho_xx(y, z) = sum_m c_m * f_y(y; 2*p, y0, alpha) * g_z(z; q, z0, beta1, beta2)
  Phi(y, z)    = sum_m c_m * f_y(y; 2*p, y0, alpha) * g_z(z; q+2, z0, beta1, beta2)
                 -> rho_yy = Phi_zz, rho_zz = Phi_yy, rho_yz = -Phi_yz
  Psi(y, z)    = sum_m c_m * f_y(y; 2*p+1, y0, alpha) * g_z(z; q+1, z0, beta1, beta2)
                 -> rho_xy = Psi_z, rho_xz = -Psi_y
  where
    f_y(y; n, y0, alpha) = y^n * 0.5 * (exp(-alpha*(y - y0)^2) + exp(-alpha*(y + y0)^2))
    g_z(z; m, z0, b1, b2) = z^m * exp(-b1*z - b2*(z - z0)^2).
  Equilibrium, surface traction-free conditions, y-symmetry, and exponential decay hold identically.

Pinned numerical score (NOT a formal continuous-domain proof):
  The checker evaluates sqrt(J_2) across:
    Stage 1: dense pinned 3D grid (interior + z=0 + exact rim x=+-sqrt(1-y^2) + unloaded x=inf),
    Stage 2: staggered midpoint grid in the active zone + 361-angle dense contact-rim scan,
    Stage 3: deterministic pure-NumPy Nelder-Mead local maximization from top peaks (3D, surface, unloaded),
    Stage 4: far-field tail grid out to y, z = 25.
  lambda_pinned = floor_6(1 / max_sqrt_J2). Any missed maximum between checked points could only
  lower the true continuous Melan bound; independent refinement is recommended for record claims.

Usage:
  python3 -I check.py <submission.json> [--quiet]
  python3 -I check.py --selftest
Prints a single-line JSON verdict as the final line of stdout.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

import numpy as np

# ---------------------------------------------------------------- pinned instances & records
SCHEMA_VERSION = "h3d-sd-v1"
NU_DEFAULT = 0.3

INSTANCES = {
    "H3D-SD-mu020": {
        "id": "H3D-SD-mu020",
        "mu": 0.20,
        "nu": NU_DEFAULT,
        "control": False,
        "record_lambda": "4.282098",
        "record_cutoff": "4.286381",
        "upper_bound_ref": 4.585109,
    },
    "H3D-SD-mu022": {
        "id": "H3D-SD-mu022",
        "mu": 0.22,
        "nu": NU_DEFAULT,
        "control": False,
        "record_lambda": "4.149060",
        "record_cutoff": "4.153210",
        "upper_bound_ref": 4.342457,
    },
    "H3D-SD-mu000": {
        "id": "H3D-SD-mu000",
        "mu": 0.00,
        "nu": NU_DEFAULT,
        "control": True,
        "record_lambda": "4.675258",
        "record_cutoff": None,
        "upper_bound_ref": 4.675355,
    },
}

MAX_BYTES = 4 * 2 ** 20
MAX_MODES = 500
ALLOWED_TOP_KEYS = {"schema_version", "instance", "modes", "comment"}
ALLOWED_MODE_KEYS = {"kind", "p", "q", "y0", "z0", "alpha", "beta1", "beta2", "coeff"}
ALLOWED_KINDS = {"rxx", "phi", "psi"}


class Invalid(Exception):
    pass


def cutoff_from(record_lam: str | None) -> str | None:
    """New record threshold: at least +0.1% above record_lambda, rounded up to 6 decimals."""
    if record_lam is None:
        return None
    val = Decimal(record_lam) * (Decimal("1") + Decimal("1e-3"))
    return str(val.quantize(Decimal("1e-6"), rounding=ROUND_CEILING))


def pin_lower(x: float) -> float:
    """Conservative 6-decimal floor for a lower-bound score."""
    return float(Decimal(x).quantize(Decimal("1e-6"), rounding=ROUND_FLOOR))


# ---------------------------------------------------------------- exact 3D Hertzian elastic stress
def _compute_MN(s: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cancellation-free M = Re(R1), N = Im(R1) where R1 = sqrt((z + i)^2 + s)."""
    A = s + z * z - 1.0
    S = np.hypot(A, 2.0 * z)
    M = np.empty_like(A)
    N = np.empty_like(A)
    pos = A >= 0.0
    Mp = np.sqrt(0.5 * (S[pos] + A[pos]))
    M[pos] = Mp
    N[pos] = np.where(Mp > 0.0, z[pos] / np.where(Mp > 0.0, Mp, 1.0), 0.0)
    neg = ~pos
    Nn = np.sqrt(0.5 * (S[neg] - A[neg]))
    N[neg] = Nn
    M[neg] = np.where(Nn > 0.0, z[neg] / np.where(Nn > 0.0, Nn, 1.0), 0.0)
    return M, N


def hertz_normal_exact(x, y, z, nu: float = NU_DEFAULT) -> np.ndarray:
    """Exact pole-free Huber (1904) normal Hertzian stress tensor (a=1, p0=1, z>=0)."""
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    s = x * x + y * y
    M, N = _compute_MN(s, z)
    S = M * M + N * N
    phi = np.arctan2(1.0, M)
    inv_M2p1 = 1.0 / (M * M + 1.0)
    one_minus_N3_over_r2 = (1.0 + N + N * N) * inv_M2p1 / (1.0 + N)
    term_r = ((1.0 - 2.0 * nu) / 3.0) * one_minus_N3_over_r2

    safe_S = np.where(S > 0.0, S, 1.0)
    N3_over_S = np.where(S > 0.0, (N ** 3) / safe_S, 0.0)
    MN2_over_S = np.where(S > 0.0, (M * N * N) / safe_S, 0.0)

    szz = -N3_over_S
    srr = term_r + N3_over_S + N * ((1.0 - nu) * M * M * inv_M2p1 + (1.0 + nu) * M * phi - 2.0)
    stt = -term_r - N * (2.0 * nu + (1.0 - nu) * M * M * inv_M2p1 - (1.0 + nu) * M * phi)
    srz_over_r = -MN2_over_S * inv_M2p1

    small = s < 1e-24
    inv_s = np.where(small, 0.0, 1.0 / np.where(small, 1.0, s))
    c2 = np.where(small, 1.0, x * x * inv_s)
    s2 = np.where(small, 0.0, y * y * inv_s)
    cs = np.where(small, 0.0, x * y * inv_s)

    sxx = srr * c2 + stt * s2
    syy = srr * s2 + stt * c2
    sxy = (srr - stt) * cs
    sxz = srz_over_r * x
    syz = srz_over_r * y
    return np.stack([sxx, syy, szz, sxy, sxz, syz], axis=-1)


def hertz_tangential_exact(x, y, z, nu: float = NU_DEFAULT) -> np.ndarray:
    """Exact pole-free Hamilton-Goodman (1966) / Hamilton (1983) tangential sliding stress tensor
    (a=1, mu*p0=1, q_x in +x, z>=0). Exact everywhere on z >= 0 including r=0 and rim (r=1, z=0).
    """
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    s = x * x + y * y
    M, N = _compute_MN(s, z)
    z1 = z + 1j
    R = M + 1j * N
    D = R + z1
    L = np.log(D)
    invD = 1.0 / D
    invD2 = invD * invD
    invD3 = invD2 * invD

    Rabs2 = M * M + N * N
    z_over_R = np.where(Rabs2 > 0.0, z * np.conj(R) / np.where(Rabs2 > 0.0, Rabs2, 1.0), 0.0 + 0.0j)

    P0_s = -0.25 * L + (-0.25 * R - 0.75 * z1 + 1j) * (0.5 * invD)
    z_P0_ss = (-0.125 * z - 0.25j * z_over_R) * invD2
    F0 = -R + z * L
    z_F0_s = -0.5 * z_over_R * (R + 1j) * invD
    P1_ss = (2.0 * R + z1 + 3j) * (invD2 / 24.0)
    z_P1_sss = (-z - 3j * z_over_R) * (invD3 / 24.0)
    P2_ss = (1.0 / 32.0) * L + (9.0 * R * R + 38.0 * R * z1 - 32j * R + 25.0 * z1 * z1 - 16j * z1) * (invD2 / 384.0)
    P2_sss = (3.0 * R + z1 + 8j) * (invD3 / 192.0)

    f0_s = P0_s.imag
    z_f0_ss = z_P0_ss.imag
    dz_f0 = F0.imag
    z_dz_f0_s = z_F0_s.imag
    g_ss = -z * P1_ss.imag + 2.0 * nu * P2_ss.imag
    g_sss = -z_P1_sss.imag + 2.0 * nu * P2_sss.imag

    sxx = 2.0 * (1.0 + nu) * (2.0 * x * f0_s) + 12.0 * x * g_ss + 8.0 * (x ** 3) * g_sss
    syy = 2.0 * nu * (2.0 * x * f0_s) + 4.0 * x * g_ss + 8.0 * x * y * y * g_sss
    szz = -2.0 * x * z_dz_f0_s
    sxy = (2.0 * y * f0_s) + 4.0 * y * g_ss + 8.0 * x * x * y * g_sss
    sxz = dz_f0 - 2.0 * z * f0_s - 4.0 * x * x * z_f0_ss
    syz = -4.0 * x * y * z_f0_ss
    return np.stack([sxx, syy, szz, sxy, sxz, syz], axis=-1)


def hertz_total(x, y, z, mu: float, nu: float = NU_DEFAULT) -> np.ndarray:
    sig = hertz_normal_exact(x, y, z, nu=nu)
    if mu != 0.0:
        sig = sig + mu * hertz_tangential_exact(x, y, z, nu=nu)
    return sig


def stress_to_dev5(sig: np.ndarray) -> np.ndarray:
    """Isometric map R^6 -> R^5 such that ||dev5||_2^2 == J_2(sig)."""
    sxx, syy, szz, sxy, sxz, syz = [sig[..., i] for i in range(6)]
    d1 = 0.5 * (sxx - syy)
    d2 = (2.0 * szz - sxx - syy) / (2.0 * math.sqrt(3.0))
    return np.stack([d1, d2, sxy, sxz, syz], axis=-1)


# ---------------------------------------------------------------- exact residual stress modes
def _eval_y_mode(Y: np.ndarray, n: int, y0: float, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """f(y) = y^n * 0.5 * (exp(-alpha*(y-y0)^2) + exp(-alpha*(y+y0)^2)), returns (f, f', f'')."""
    d1 = Y - y0
    d2 = Y + y0
    e1 = np.exp(-alpha * d1 * d1)
    e2 = np.exp(-alpha * d2 * d2)
    E = 0.5 * (e1 + e2)
    Ep = 0.5 * (-2.0 * alpha * d1 * e1 - 2.0 * alpha * d2 * e2)
    Epp = 0.5 * (
        (4.0 * alpha * alpha * d1 * d1 - 2.0 * alpha) * e1
        + (4.0 * alpha * alpha * d2 * d2 - 2.0 * alpha) * e2
    )
    if n == 0:
        return E, Ep, Epp
    if n == 1:
        return Y * E, E + Y * Ep, 2.0 * Ep + Y * Epp
    yn = Y ** n
    ym1 = Y ** (n - 1)
    ym2 = Y ** (n - 2)
    return yn * E, n * ym1 * E + yn * Ep, n * (n - 1) * ym2 * E + 2.0 * n * ym1 * Ep + yn * Epp


def _eval_z_mode(Z: np.ndarray, m: int, z0: float, beta1: float, beta2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """g(z) = z^m * exp(-beta1*z - beta2*(z-z0)^2), returns (g, g', g'')."""
    d = Z - z0
    arg = -beta1 * Z - beta2 * d * d
    E = np.exp(arg)
    a1 = -beta1 - 2.0 * beta2 * d
    a2 = -2.0 * beta2
    Ep = a1 * E
    Epp = (a1 * a1 + a2) * E
    if m == 0:
        return E, Ep, Epp
    if m == 1:
        return Z * E, E + Z * Ep, 2.0 * Ep + Z * Epp
    zm = Z ** m
    zm1 = Z ** (m - 1)
    zm2 = Z ** (m - 2)
    return zm * E, m * zm1 * E + zm * Ep, m * (m - 1) * zm2 * E + 2.0 * m * zm1 * Ep + zm * Epp


def _compile_modes(modes: list[dict]) -> dict:
    """Pack modes by kind into contiguous NumPy arrays for fast vectorized evaluation."""
    packed = {}
    for kind in ("rxx", "phi", "psi"):
        sub = [m for m in modes if m["kind"] == kind and m["coeff"] != 0.0]
        if not sub:
            packed[kind] = None
            continue
        p = np.array([m["p"] for m in sub], dtype=np.int64)
        q = np.array([m["q"] for m in sub], dtype=np.int64)
        if kind == "rxx":
            n_arr, m_arr = 2 * p, q
        elif kind == "phi":
            n_arr, m_arr = 2 * p, q + 2
        else:
            n_arr, m_arr = 2 * p + 1, q + 1
        packed[kind] = {
            "n": n_arr,
            "m": m_arr,
            "y0": np.array([m["y0"] for m in sub], dtype=np.float64),
            "z0": np.array([m["z0"] for m in sub], dtype=np.float64),
            "alpha": np.array([m["alpha"] for m in sub], dtype=np.float64),
            "b1": np.array([m["beta1"] for m in sub], dtype=np.float64),
            "b2": np.array([m["beta2"] for m in sub], dtype=np.float64),
            "c": np.array([m["coeff"] for m in sub], dtype=np.float64),
        }
    return packed


def _eval_y_vec(y: float, n: np.ndarray, y0: np.ndarray, alpha: np.ndarray):
    d1 = y - y0
    d2 = y + y0
    e1 = np.exp(-alpha * d1 * d1)
    e2 = np.exp(-alpha * d2 * d2)
    E = 0.5 * (e1 + e2)
    Ep = 0.5 * (-2.0 * alpha * d1 * e1 - 2.0 * alpha * d2 * e2)
    Epp = 0.5 * (
        (4.0 * alpha * alpha * d1 * d1 - 2.0 * alpha) * e1
        + (4.0 * alpha * alpha * d2 * d2 - 2.0 * alpha) * e2
    )
    yn = np.where(n == 0, 1.0, y ** np.maximum(n, 0))
    ym1 = np.where(n == 0, 0.0, np.where(n == 1, 1.0, y ** np.maximum(n - 1, 0)))
    ym2 = np.where(n <= 1, 0.0, np.where(n == 2, 1.0, y ** np.maximum(n - 2, 0)))
    f = yn * E
    fp = n * ym1 * E + yn * Ep
    fpp = n * (n - 1) * ym2 * E + 2.0 * n * ym1 * Ep + yn * Epp
    return f, fp, fpp


def _eval_z_vec(z: float, m: np.ndarray, z0: np.ndarray, b1: np.ndarray, b2: np.ndarray):
    d = z - z0
    E = np.exp(-b1 * z - b2 * d * d)
    a1 = -b1 - 2.0 * b2 * d
    a2 = -2.0 * b2
    Ep = a1 * E
    Epp = (a1 * a1 + a2) * E
    zm = np.where(m == 0, 1.0, z ** np.maximum(m, 0))
    zm1 = np.where(m == 0, 0.0, np.where(m == 1, 1.0, z ** np.maximum(m - 1, 0)))
    zm2 = np.where(m <= 1, 0.0, np.where(m == 2, 1.0, z ** np.maximum(m - 2, 0)))
    g = zm * E
    gp = m * zm1 * E + zm * Ep
    gpp = m * (m - 1) * zm2 * E + 2.0 * m * zm1 * Ep + zm * Epp
    return g, gp, gpp


def _eval_residual_scalar6(y: float, z: float, packed: dict) -> np.ndarray:
    out = np.zeros(6, dtype=np.float64)
    p = packed["rxx"]
    if p is not None:
        fy, _, _ = _eval_y_vec(y, p["n"], p["y0"], p["alpha"])
        gz, _, _ = _eval_z_vec(z, p["m"], p["z0"], p["b1"], p["b2"])
        out[0] = float(np.dot(p["c"], fy * gz))
    p = packed["phi"]
    if p is not None:
        fy, fyp, fypp = _eval_y_vec(y, p["n"], p["y0"], p["alpha"])
        gz, gzp, gzpp = _eval_z_vec(z, p["m"], p["z0"], p["b1"], p["b2"])
        c = p["c"]
        out[1] = float(np.dot(c, fy * gzpp))
        out[2] = float(np.dot(c, fypp * gz))
        out[5] = float(-np.dot(c, fyp * gzp))
    p = packed["psi"]
    if p is not None:
        fy, fyp, _ = _eval_y_vec(y, p["n"], p["y0"], p["alpha"])
        gz, gzp, _ = _eval_z_vec(z, p["m"], p["z0"], p["b1"], p["b2"])
        c = p["c"]
        out[3] = float(np.dot(c, fy * gzp))
        out[4] = float(-np.dot(c, fyp * gz))
    return out


def eval_residual_stress6(Y: np.ndarray, Z: np.ndarray, modes: list[dict]) -> np.ndarray:
    """Evaluate exact 6-component residual stress tensor [rxx, ryy, rzz, rxy, rxz, ryz] at (Y, Z)."""
    Y, Z = np.broadcast_arrays(np.asarray(Y, float), np.asarray(Z, float))
    out = np.zeros(Y.shape + (6,), dtype=np.float64)
    for md in modes:
        c = md["coeff"]
        if c == 0.0:
            continue
        kind = md["kind"]
        p, q = md["p"], md["q"]
        y0, z0 = md["y0"], md["z0"]
        alpha, b1, b2 = md["alpha"], md["beta1"], md["beta2"]
        if kind == "rxx":
            fy, _, _ = _eval_y_mode(Y, 2 * p, y0, alpha)
            gz, _, _ = _eval_z_mode(Z, q, z0, b1, b2)
            out[..., 0] += c * fy * gz
        elif kind == "phi":
            fy, fyp, fypp = _eval_y_mode(Y, 2 * p, y0, alpha)
            gz, gzp, gzpp = _eval_z_mode(Z, q + 2, z0, b1, b2)
            out[..., 1] += c * fy * gzpp
            out[..., 2] += c * fypp * gz
            out[..., 5] += -c * fyp * gzp
        elif kind == "psi":
            fy, fyp, _ = _eval_y_mode(Y, 2 * p + 1, y0, alpha)
            gz, gzp, _ = _eval_z_mode(Z, q + 1, z0, b1, b2)
            out[..., 3] += c * fy * gzp
            out[..., 4] += -c * fyp * gz
    return out


# ---------------------------------------------------------------- input validation
def _check_num(val, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise Invalid(f"'{name}' must be a number")
    x = float(val)
    if not math.isfinite(x):
        raise Invalid(f"'{name}' must be finite")
    if x < lo or x > hi:
        raise Invalid(f"'{name}'={x} outside allowed range [{lo}, {hi}]")
    return x


def _check_int(val, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise Invalid(f"'{name}' must be an integer")
    if val < lo or val > hi:
        raise Invalid(f"'{name}'={val} outside allowed range [{lo}, {hi}]")
    return val


def load_submission(path: str) -> tuple[dict, str]:
    raw = open(path, "rb").read()
    if len(raw) > MAX_BYTES:
        raise Invalid(f"file larger than {MAX_BYTES} bytes")
    sha256 = hashlib.sha256(raw).hexdigest()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]

    def bad_const(name):
        raise Invalid(f"non-finite JSON constant '{name}'")

    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=bad_const)
    except (UnicodeDecodeError, json.JSONDecodeError) as ex:
        raise Invalid(f"invalid UTF-8 JSON: {ex}")
    if not isinstance(data, dict):
        raise Invalid("top level must be a JSON object")
    extra = set(data) - ALLOWED_TOP_KEYS
    if extra:
        raise Invalid(f"unknown top-level keys {sorted(extra)}")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise Invalid(f"schema_version must be '{SCHEMA_VERSION}'")
    inst_id = data.get("instance")
    if inst_id not in INSTANCES:
        raise Invalid(f"unknown instance '{inst_id}'; expected one of {sorted(INSTANCES)}")
    if "comment" in data:
        if not isinstance(data["comment"], str) or len(data["comment"]) > 2000:
            raise Invalid("'comment' must be a string of at most 2000 characters")
    modes_raw = data.get("modes")
    if not isinstance(modes_raw, list):
        raise Invalid("'modes' must be a list")
    if len(modes_raw) > MAX_MODES:
        raise Invalid(f"too many modes ({len(modes_raw)} > {MAX_MODES})")
    modes = []
    for idx, m in enumerate(modes_raw):
        if not isinstance(m, dict):
            raise Invalid(f"mode {idx}: must be an object")
        missing = ALLOWED_MODE_KEYS - set(m)
        extra_m = set(m) - ALLOWED_MODE_KEYS
        if missing or extra_m:
            raise Invalid(f"mode {idx}: keys must match {sorted(ALLOWED_MODE_KEYS)}")
        kind = m["kind"]
        if kind not in ALLOWED_KINDS:
            raise Invalid(f"mode {idx}: kind '{kind}' not in {sorted(ALLOWED_KINDS)}")
        p = _check_int(m["p"], f"modes[{idx}].p", 0, 6)
        q = _check_int(m["q"], f"modes[{idx}].q", 0, 6)
        y0 = _check_num(m["y0"], f"modes[{idx}].y0", 0.0, 4.0)
        z0 = _check_num(m["z0"], f"modes[{idx}].z0", 0.0, 4.0)
        alpha = _check_num(m["alpha"], f"modes[{idx}].alpha", 0.1, 100.0)
        beta1 = _check_num(m["beta1"], f"modes[{idx}].beta1", 0.0, 100.0)
        beta2 = _check_num(m["beta2"], f"modes[{idx}].beta2", 0.0, 100.0)
        if beta1 + beta2 < 0.1:
            raise Invalid(f"mode {idx}: beta1 + beta2 must be >= 0.1 for exponential decay")
        coeff = _check_num(m["coeff"], f"modes[{idx}].coeff", -1e6, 1e6)
        modes.append({
            "kind": kind, "p": p, "q": q, "y0": y0, "z0": z0,
            "alpha": alpha, "beta1": beta1, "beta2": beta2, "coeff": coeff,
        })
    return {"instance": inst_id, "modes": modes}, sha256


# ---------------------------------------------------------------- deterministic pure-NumPy Nelder-Mead
def _nelder_mead_maximize(fn, x0: np.ndarray, step: np.ndarray, max_evals: int = 120) -> tuple[float, np.ndarray]:
    """Deterministic Nelder-Mead maximization (no SciPy dependency)."""
    n = len(x0)
    simplex = np.tile(x0, (n + 1, 1))
    for i in range(n):
        simplex[i + 1, i] += step[i]
    vals = np.array([fn(v) for v in simplex], dtype=np.float64)
    evals = n + 1
    while evals < max_evals:
        order = np.argsort(vals)[::-1]  # descending: 0 is best, n is worst
        simplex = simplex[order]
        vals = vals[order]
        if vals[0] - vals[-1] < 1e-13 * max(1.0, abs(vals[0])):
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        vr = fn(xr)
        evals += 1
        if vals[-2] <= vr <= vals[0]:
            simplex[-1], vals[-1] = xr, vr
        elif vr > vals[0]:
            xe = centroid + 2.0 * (xr - centroid)
            ve = fn(xe)
            evals += 1
            if ve > vr:
                simplex[-1], vals[-1] = xe, ve
            else:
                simplex[-1], vals[-1] = xr, vr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            vc = fn(xc)
            evals += 1
            if vc > vals[-1]:
                simplex[-1], vals[-1] = xc, vc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = fn(simplex[i])
                    evals += 1
    best = int(np.argmax(vals))
    return float(vals[best]), simplex[best].copy()


# ---------------------------------------------------------------- pinned verification
def _build_pinned_grids():
    y_main = np.unique(np.concatenate([
        np.linspace(0.0, 1.20, 31),
        [1.35, 1.55, 1.85, 2.30, 3.00, 4.20, 6.00, 9.00],
    ]))
    z_main = np.unique(np.concatenate([
        [0.0, 0.005, 0.012, 0.025, 0.045, 0.075],
        np.linspace(0.11, 0.80, 24),
        [0.95, 1.20, 1.60, 2.20, 3.20, 5.00, 8.00],
    ]))
    rim_x = [math.sqrt(max(0.0, 1.0 - y * y)) for y in y_main if y <= 1.0]
    x_main = np.unique(np.concatenate([
        np.linspace(-4.0, -1.1, 12),
        np.linspace(-1.0, 1.0, 81),
        np.linspace(1.1, 4.0, 12),
        rim_x, [-r for r in rim_x],
    ]))
    # Staggered midpoint grid in the active zone:
    y_mid = 0.5 * (y_main[:32][:-1] + y_main[:32][1:])
    z_mid = 0.5 * (z_main[:31][:-1] + z_main[:31][1:])
    x_mid = np.linspace(-1.5125, 1.5125, 122)
    return x_main, y_main, z_main, x_mid, y_mid, z_mid


def _select_separated_peaks(j2_arr: np.ndarray, coords_tuple, k: int, min_sep: float) -> list[tuple[float, np.ndarray]]:
    flat_idx = np.argsort(j2_arr.ravel())[::-1]
    shape = j2_arr.shape
    chosen = []
    for idx in flat_idx:
        multi = np.unravel_index(int(idx), shape)
        pt = np.array([coords_tuple[d][multi[d]] for d in range(len(shape))], dtype=np.float64)
        if all(float(np.linalg.norm(pt - c_pt)) >= min_sep for _, c_pt in chosen):
            chosen.append((float(j2_arr[multi]), pt))
            if len(chosen) >= k:
                break
    return chosen


def evaluate_certificate(inst: dict, modes: list[dict], log=None) -> dict:
    t0 = time.time()
    mu = inst["mu"]
    nu = inst["nu"]
    x_main, y_main, z_main, x_mid, y_mid, z_mid = _build_pinned_grids()

    # Stage 1: Main pinned 3D grid + unloaded x = inf
    Ym, Zm = np.meshgrid(y_main, z_main, indexing="ij")
    rho_m = stress_to_dev5(eval_residual_stress6(Ym, Zm, modes))  # (Ny, Nz, 5)
    j2_unloaded_m = np.sum(rho_m * rho_m, axis=-1)

    max_j2_s1 = float(np.max(j2_unloaded_m))
    iu = np.unravel_index(int(np.argmax(j2_unloaded_m)), j2_unloaded_m.shape)
    worst_s1 = ("unloaded", math.inf, float(y_main[iu[0]]), float(z_main[iu[1]]))

    # Evaluate loaded slices in chunks over x to keep peak memory small (~30 MB):
    max_j2_yz = np.zeros_like(j2_unloaded_m)
    argmax_x_yz = np.zeros(j2_unloaded_m.shape, dtype=np.int32)
    for ix, xv in enumerate(x_main):
        dev_e = stress_to_dev5(hertz_total(xv, Ym, Zm, mu=mu, nu=nu))
        tot = dev_e + rho_m
        j2 = np.sum(tot * tot, axis=-1)
        better = j2 > max_j2_yz
        max_j2_yz = np.where(better, j2, max_j2_yz)
        argmax_x_yz = np.where(better, ix, argmax_x_yz)

    j2_loaded_peak = float(np.max(max_j2_yz))
    if j2_loaded_peak >= max_j2_s1:
        il = np.unravel_index(int(np.argmax(max_j2_yz)), max_j2_yz.shape)
        max_j2_s1 = j2_loaded_peak
        worst_s1 = ("loaded", float(x_main[argmax_x_yz[il]]), float(y_main[il[0]]), float(z_main[il[1]]))

    # Stage 2: Staggered midpoint grid + dense 361-angle contact rim (r=1, z=0)
    Ys, Zs = np.meshgrid(y_mid, z_mid, indexing="ij")
    rho_s = stress_to_dev5(eval_residual_stress6(Ys, Zs, modes))
    max_j2_s2 = float(np.max(np.sum(rho_s * rho_s, axis=-1)))
    is_u = np.unravel_index(int(np.argmax(np.sum(rho_s * rho_s, axis=-1))), Ys.shape)
    worst_s2 = ("unloaded_mid", math.inf, float(y_mid[is_u[0]]), float(z_mid[is_u[1]]))
    for xv in x_mid:
        dev_e = stress_to_dev5(hertz_total(xv, Ys, Zs, mu=mu, nu=nu))
        j2 = np.sum((dev_e + rho_s) ** 2, axis=-1)
        pk = float(np.max(j2))
        if pk > max_j2_s2:
            il = np.unravel_index(int(np.argmax(j2)), j2.shape)
            max_j2_s2 = pk
            worst_s2 = ("loaded_mid", float(xv), float(y_mid[il[0]]), float(z_mid[il[1]]))

    # Dense contact-rim scan on z = 0, r = 1 (trailing & leading halves):
    thetas = np.linspace(0.0, math.pi, 361)
    xr = np.cos(thetas)
    yr = np.sin(thetas)
    zr = np.zeros_like(thetas)
    dev_rim = stress_to_dev5(hertz_total(xr, yr, zr, mu=mu, nu=nu))
    rho_rim = stress_to_dev5(eval_residual_stress6(yr, zr, modes))
    j2_rim = np.sum((dev_rim + rho_rim) ** 2, axis=-1)
    pk_rim = float(np.max(j2_rim))
    if pk_rim > max_j2_s2:
        ir = int(np.argmax(j2_rim))
        max_j2_s2 = pk_rim
        worst_s2 = ("contact_rim", float(xr[ir]), float(yr[ir]), 0.0)

    # Stage 3: Deterministic continuous Nelder-Mead local maximization from top peaks
    packed = _compile_modes(modes)

    def eval_pt_3d(v: np.ndarray) -> float:
        xv, yv, zv = float(v[0]), abs(float(v[1])), abs(float(v[2]))
        d = stress_to_dev5(hertz_total(xv, yv, zv, mu=mu, nu=nu))
        r = stress_to_dev5(_eval_residual_scalar6(yv, zv, packed))
        t = d + r
        return float(np.dot(t, t))

    def eval_pt_surf(v: np.ndarray) -> float:
        xv, yv = float(v[0]), abs(float(v[1]))
        d = stress_to_dev5(hertz_total(xv, yv, 0.0, mu=mu, nu=nu))
        r = stress_to_dev5(_eval_residual_scalar6(yv, 0.0, packed))
        t = d + r
        return float(np.dot(t, t))

    def eval_pt_unloaded(v: np.ndarray) -> float:
        yv, zv = abs(float(v[0])), abs(float(v[1]))
        r = stress_to_dev5(_eval_residual_scalar6(yv, zv, packed))
        return float(np.dot(r, r))

    max_j2_s3 = max(max_j2_s1, max_j2_s2)
    worst_s3 = worst_s1 if max_j2_s1 >= max_j2_s2 else worst_s2

    # Top 12 separated 3D peaks from Stage 1 + worst from Stage 2:
    peaks_yz = _select_separated_peaks(max_j2_yz, (y_main, z_main), k=12, min_sep=0.12)
    seeds_3d = []
    for _, yz_pt in peaks_yz:
        iy = int(np.argmin(np.abs(y_main - yz_pt[0])))
        iz = int(np.argmin(np.abs(z_main - yz_pt[1])))
        seeds_3d.append(np.array([float(x_main[argmax_x_yz[iy, iz]]), yz_pt[0], yz_pt[1]]))
    if math.isfinite(worst_s2[1]):
        seeds_3d.append(np.array([worst_s2[1], worst_s2[2], worst_s2[3]]))

    for sd in seeds_3d:
        v_opt, p_opt = _nelder_mead_maximize(eval_pt_3d, sd, np.array([0.025, 0.025, 0.015]), max_evals=140)
        if v_opt > max_j2_s3:
            max_j2_s3 = v_opt
            worst_s3 = ("refined_3d", float(p_opt[0]), abs(float(p_opt[1])), abs(float(p_opt[2])))

    # Top 8 surface seeds on z = 0:
    j2_surf_y = max_j2_yz[:, 0]
    order_sy = np.argsort(j2_surf_y)[::-1]
    surf_seeds = []
    for iy in order_sy:
        yv = float(y_main[int(iy)])
        if all(abs(yv - s[1]) >= 0.08 for s in surf_seeds):
            surf_seeds.append(np.array([float(x_main[argmax_x_yz[int(iy), 0]]), yv]))
            if len(surf_seeds) >= 8:
                break
    ir = int(np.argmax(j2_rim))
    surf_seeds.append(np.array([float(xr[ir]), float(yr[ir])]))
    for sd in surf_seeds:
        v_opt, p_opt = _nelder_mead_maximize(eval_pt_surf, sd, np.array([0.02, 0.02]), max_evals=120)
        if v_opt > max_j2_s3:
            max_j2_s3 = v_opt
            worst_s3 = ("refined_surface", float(p_opt[0]), abs(float(p_opt[1])), 0.0)

    # Top 4 unloaded residual-stress seeds:
    peaks_u = _select_separated_peaks(j2_unloaded_m, (y_main, z_main), k=4, min_sep=0.15)
    for _, yz_pt in peaks_u:
        v_opt, p_opt = _nelder_mead_maximize(eval_pt_unloaded, yz_pt, np.array([0.03, 0.02]), max_evals=100)
        if v_opt > max_j2_s3:
            max_j2_s3 = v_opt
            worst_s3 = ("refined_unloaded", math.inf, abs(float(p_opt[0])), abs(float(p_opt[1])))

    # Stage 4: Far-field tail verification out to y, z = 25
    yt = np.array([0.0, 2.0, 6.0, 12.0, 18.0, 25.0])
    zt = np.array([0.0, 2.0, 6.0, 12.0, 18.0, 25.0])
    Yt, Zt = np.meshgrid(yt, zt, indexing="ij")
    mask_far = (Yt >= 10.0) | (Zt >= 10.0)
    rho_t = stress_to_dev5(eval_residual_stress6(Yt[mask_far], Zt[mask_far], modes))
    max_j2_s4 = float(np.max(np.sum(rho_t * rho_t, axis=-1)))
    for xv in (0.0, -1.0, 1.0):
        dev_t = stress_to_dev5(hertz_total(xv, Yt[mask_far], Zt[mask_far], mu=mu, nu=nu))
        max_j2_s4 = max(max_j2_s4, float(np.max(np.sum((dev_t + rho_t) ** 2, axis=-1))))

    # Check exact surface traction-free BC residual on z = 0 (sanity check; identically 0):
    rho_z0 = eval_residual_stress6(y_main, np.zeros_like(y_main), modes)
    bc_residual = float(np.max(np.abs(rho_z0[:, [2, 4, 5]])))

    max_j2 = max(max_j2_s1, max_j2_s2, max_j2_s3, max_j2_s4)
    worst = worst_s3 if max_j2_s3 >= max_j2_s4 else ("far_field", math.nan, math.nan, math.nan)
    max_sqrt_j2 = math.sqrt(max_j2)
    lam_raw = 1.0 / max_sqrt_j2
    lam_pinned = pin_lower(lam_raw)

    rec = inst["record_lambda"]
    cut = inst["record_cutoff"]
    new_rec = None if (cut is None or inst["control"]) else (Decimal(repr(lam_pinned)) >= Decimal(cut))
    note = None
    if new_rec is True or (cut is not None and not inst["control"] and abs(lam_pinned - float(cut)) <= 1e-3):
        note = (
            "lambda_pinned is a pinned numerical benchmark score (not a formal continuous-domain proof); "
            "independent denser refinement is recommended for record claims."
        )

    res = {
        "instance": inst["id"],
        "mu": mu,
        "nu": nu,
        "control_instance": inst["control"],
        "n_modes": len(modes),
        "lambda_pinned": lam_pinned,
        "lambda_raw": round(lam_raw, 10),
        "max_sqrt_J2": round(max_sqrt_j2, 10),
        "stage1_grid_lambda": round(1.0 / math.sqrt(max_j2_s1), 8),
        "stage2_staggered_rim_lambda": round(1.0 / math.sqrt(max_j2_s2), 8),
        "stage3_refined_lambda": round(1.0 / math.sqrt(max_j2_s3), 8),
        "stage4_farfield_sqrt_J2": round(math.sqrt(max_j2_s4), 10),
        "surface_bc_residual": bc_residual,
        "worst_kind": worst[0],
        "worst_point": {
            "x": None if not math.isfinite(worst[1]) else round(worst[1], 6),
            "y": None if not math.isfinite(worst[2]) else round(worst[2], 6),
            "z": None if not math.isfinite(worst[3]) else round(worst[3], 6),
        },
        "upper_bound_ref": inst["upper_bound_ref"],
        "record_lambda": rec,
        "record_cutoff": cut,
        "new_record": new_rec,
        "refinement_note": note,
        "seconds": round(time.time() - t0, 2),
    }
    if log:
        log(
            f"[{inst['id']}] modes={len(modes)}  lambda_pinned={lam_pinned:.6f}  "
            f"(s1={res['stage1_grid_lambda']:.6f}, s2={res['stage2_staggered_rim_lambda']:.6f}, "
            f"s3={res['stage3_refined_lambda']:.6f})  worst={worst[0]}@{res['worst_point']}  ({res['seconds']} s)"
        )
    return res


def run_selftest() -> int:
    """Fast built-in sanity check of physics identities and checker invariants."""
    # 1. Exact Huber normal + Hamilton-Goodman trailing edge at z=0:
    t_trail = hertz_tangential_exact(-1.0, 0.0, 0.0, nu=0.3)
    exp_sxx = math.pi * (4.0 + 0.3) / 8.0
    assert abs(t_trail[0] - exp_sxx) < 1e-14, f"trailing edge mismatch: {t_trail[0]} vs {exp_sxx}"
    # 2. Exact contact rim (0.6, 0.8, 0.0):
    t_rim = hertz_tangential_exact(0.6, 0.8, 0.0, nu=0.3)
    assert abs(t_rim[0] - (-math.pi * 4.3 * 0.6 / 8.0)) < 1e-14
    assert abs(t_rim[3] - (-math.pi * 1.7 * 0.8 / 8.0)) < 1e-14
    # 3. Equilibrium div(rho) = 0 and surface BCs for sample modes:
    test_modes = [
        {"kind": "rxx", "p": 1, "q": 1, "y0": 0.4, "z0": 0.2, "alpha": 1.7, "beta1": 1.2, "beta2": 2.3, "coeff": -0.5},
        {"kind": "phi", "p": 1, "q": 1, "y0": 0.4, "z0": 0.2, "alpha": 1.7, "beta1": 1.2, "beta2": 2.3, "coeff": 0.8},
        {"kind": "psi", "p": 1, "q": 1, "y0": 0.4, "z0": 0.2, "alpha": 1.7, "beta1": 1.2, "beta2": 2.3, "coeff": -0.6},
    ]
    h = 1e-6
    y0, z0 = 0.53, 0.37
    ry = (eval_residual_stress6(y0 + h, z0, test_modes) - eval_residual_stress6(y0 - h, z0, test_modes)) / (2 * h)
    rz = (eval_residual_stress6(y0, z0 + h, test_modes) - eval_residual_stress6(y0, z0 - h, test_modes)) / (2 * h)
    assert abs(ry[3] + rz[4]) < 1e-8, f"div_x nonzero: {ry[3] + rz[4]}"
    assert abs(ry[1] + rz[5]) < 1e-8, f"div_y nonzero: {ry[1] + rz[5]}"
    assert abs(ry[5] + rz[2]) < 1e-8, f"div_z nonzero: {ry[5] + rz[2]}"
    rz0 = eval_residual_stress6(np.array([0.0, 0.5, 1.2]), np.zeros(3), test_modes)
    assert float(np.max(np.abs(rz0[:, [2, 4, 5]]))) == 0.0
    # 4. Elastic limit control (empty modes at mu = 0 -> Huber 1904: 2.79345):
    res0 = evaluate_certificate(INSTANCES["H3D-SD-mu000"], [], log=None)
    assert abs(res0["lambda_pinned"] - 2.79345) < 1e-4, f"elastic limit mismatch: {res0['lambda_pinned']}"
    print(json.dumps({"selftest": "PASS", "elastic_limit_mu000": res0["lambda_pinned"]}))
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    if argv[1] == "--selftest":
        return run_selftest()
    quiet = "--quiet" in argv
    verdict = {"valid": False}
    try:
        sub, sha256 = load_submission(argv[1])
        inst = INSTANCES[sub["instance"]]
        res = evaluate_certificate(inst, sub["modes"], log=None if quiet else print)
        verdict.update(valid=True, submission_sha256=sha256, **res)
    except Invalid as ex:
        verdict["reason"] = str(ex)
    print(json.dumps(verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
