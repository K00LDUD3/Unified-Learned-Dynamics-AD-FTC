"""Nonlinear dynamics & convex geometry utilities:
- Actuator effectiveness matrix & Dyad-Rank Identifiability (Theorem 1)
- Attainable Moment Set (AMS) zonotope geometry & support function
- Floquet monodromy matrix & multiplier computation along periodic orbits
"""
from __future__ import annotations

import itertools
import numpy as np
from scipy.spatial import ConvexHull


def build_effectiveness_matrix(angles_deg: list[float]) -> np.ndarray:
    """Build 2 x m actuator effectiveness matrix from actuator thrust angles."""
    th = np.deg2rad(np.asarray(angles_deg, dtype=float))
    return np.vstack([np.cos(th), np.sin(th)])


def dyad_identifiability_metrics(B: np.ndarray) -> dict:
    """Compute Theorem 1 passive identifiability metrics for B in R^{d x m}.

    Under nominal pseudo-inverse allocation u = B^+ v, the delivered virtual force is
        v_act = B D(alpha) B^+ v = sum_i alpha_i P_i v,
    where P_i = (b_i b_i^T) (B B^T)^{-1}.
    Individual alpha_i are passively identifiable from trajectory anisotropy iff
    {vec(P_i)}_{i=1}^m are linearly independent (full column rank m).
    """
    d, m = B.shape
    BBt_inv = np.linalg.pinv(B @ B.T)
    cols = []
    for i in range(m):
        bi = B[:, i : i + 1]
        Pi = (bi @ bi.T) @ BBt_inv
        cols.append(Pi.reshape(-1))
    M_dyad = np.column_stack(cols)  # (d^2, m)
    svals = np.linalg.svd(M_dyad, compute_uv=False)
    rank = int(np.sum(svals > 1e-9))
    cond = float(svals[0] / svals[-1]) if svals[-1] > 1e-12 else float("inf")
    return {
        "d": d,
        "m": m,
        "sym_dim": d * (d + 1) // 2,
        "dyad_rank": rank,
        "passively_identifiable": bool(rank == m),
        "singular_values": svals.tolist(),
        "condition_number": cond,
    }


def ams_support(B: np.ndarray, alpha: np.ndarray, u_max: float, u_hat: np.ndarray) -> float:
    """Support function h_AMS(u_hat) = max_{|u|_inf <= u_max} u_hat^T B D(alpha) u."""
    cols = B * np.asarray(alpha, dtype=float).reshape(1, -1)
    return float(u_max * np.sum(np.abs(u_hat @ cols)))


def ams_inradius(B: np.ndarray, alpha: np.ndarray, u_max: float, n_angles: int = 720) -> float:
    """Worst-case (minimum) AMS radius over all directions in R^2."""
    thetas = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    u_hats = np.vstack([np.cos(thetas), np.sin(thetas)])  # (2, N)
    cols = B * np.asarray(alpha, dtype=float).reshape(1, -1)  # (2, m)
    supports = u_max * np.sum(np.abs(u_hats.T @ cols), axis=1)
    return float(np.min(supports))


def ams_vertices_2d(B: np.ndarray, alpha: np.ndarray, u_max: float) -> np.ndarray:
    """Exact 2D convex hull vertices of the AMS zonotope."""
    m = B.shape[1]
    B_eff = B * np.asarray(alpha, dtype=float).reshape(1, -1)
    corners = np.array(list(itertools.product([-u_max, u_max], repeat=m)))
    pts = corners @ B_eff.T
    hull = ConvexHull(pts)
    return pts[hull.vertices]


def authority_margin(v: np.ndarray, B: np.ndarray, alpha: np.ndarray, u_max: float) -> float:
    """Authority margin mu = ||v|| / h_AMS(v / ||v||; alpha).
    mu < 1: strictly inside AMS (physically feasible).
    mu >= 1: outside AMS (saturation unavoidable).
    """
    vnorm = float(np.linalg.norm(v))
    if vnorm < 1e-12:
        return 0.0
    h = ams_support(B, alpha, u_max, v / vnorm)
    if h < 1e-12:
        return float("inf")
    return vnorm / h


def compute_floquet_multipliers_hopf(
    mu: float,
    omega: float,
    R: float,
    W: float,
    kp: float,
    ki: float,
    B: np.ndarray,
    alpha: np.ndarray,
    u_max: float,
    allocator_fn=None,
    n_periods_settle: int = 8,
    dt: float = 0.005,
) -> dict:
    """Compute periodic orbit and Floquet multipliers of the closed-loop Hopf+PI system
    via finite-difference monodromy matrix over one period T = 2*pi/W.
    State is augmented s = [x1, x2, int_e1, int_e2] in R^4.
    """
    T = 2.0 * np.pi / W
    steps_per_period = int(round(T / dt))
    h = T / steps_per_period
    B_nom_pinv = np.linalg.pinv(B)
    B_eff = B * np.asarray(alpha, dtype=float).reshape(1, -1)

    def rhs(t: float, s: np.ndarray) -> np.ndarray:
        x = s[:2]
        ei = s[2:4]
        x_r = np.array([R * np.cos(W * t), R * np.sin(W * t)])
        dref = np.array([-R * W * np.sin(W * t), R * W * np.cos(W * t)])
        fx_r = np.array([
            mu * x_r[0] - omega * x_r[1] - x_r[0] * (R * R),
            omega * x_r[0] + mu * x_r[1] - x_r[1] * (R * R),
        ])
        v_ff = dref - fx_r
        err = x - x_r
        v_cmd = v_ff - kp * err - ki * ei
        if allocator_fn is None:
            u_cmd = np.clip(B_nom_pinv @ v_cmd, -u_max, u_max)
        else:
            u_cmd = np.clip(allocator_fn(v_cmd, B_nom_pinv @ v_cmd), -u_max, u_max)
        v_act = B_eff @ u_cmd
        r2 = x[0] ** 2 + x[1] ** 2
        drift = np.array([
            mu * x[0] - omega * x[1] - x[0] * r2,
            omega * x[0] + mu * x[1] - x[1] * r2,
        ])
        # Anti-windup leak on integrator if saturated
        dei = err
        return np.concatenate([drift + v_act, dei])

    def step_rk4(t: float, s: np.ndarray) -> np.ndarray:
        k1 = rhs(t, s)
        k2 = rhs(t + 0.5 * h, s + 0.5 * h * k1)
        k3 = rhs(t + 0.5 * h, s + 0.5 * h * k2)
        k4 = rhs(t + h, s + h * k3)
        return s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Settle onto periodic orbit
    s = np.array([R, 0.0, 0.0, 0.0], dtype=float)
    t = 0.0
    for _ in range(n_periods_settle * steps_per_period):
        s = step_rk4(t, s)
        t += h

    # Record one period & compute monodromy matrix by central finite differences
    s_star = s.copy()
    orbit = np.zeros((steps_per_period + 1, 4))
    sat_frac = 0.0
    max_mu = 0.0
    s_cur = s_star.copy()
    t_cur = t
    orbit[0] = s_cur
    for k in range(steps_per_period):
        x = s_cur[:2]
        ei = s_cur[2:4]
        x_r = np.array([R * np.cos(W * t_cur), R * np.sin(W * t_cur)])
        dref = np.array([-R * W * np.sin(W * t_cur), R * W * np.cos(W * t_cur)])
        fx_r = np.array([
            mu * x_r[0] - omega * x_r[1] - x_r[0] * (R * R),
            omega * x_r[0] + mu * x_r[1] - x_r[1] * (R * R),
        ])
        v_cmd = (dref - fx_r) - kp * (x - x_r) - ki * ei
        u_raw = B_nom_pinv @ v_cmd if allocator_fn is None else allocator_fn(v_cmd, B_nom_pinv @ v_cmd)
        if np.max(np.abs(u_raw)) >= u_max - 1e-6:
            sat_frac += 1.0
        max_mu = max(max_mu, authority_margin(v_cmd, B, alpha, u_max))
        s_cur = step_rk4(t_cur, s_cur)
        t_cur += h
        orbit[k + 1] = s_cur
    sat_frac /= steps_per_period

    eps = 1e-5
    M = np.zeros((4, 4))
    for j in range(4):
        sp = s_star.copy()
        sm = s_star.copy()
        sp[j] += eps
        sm[j] -= eps
        tp, tm = t, t
        for _ in range(steps_per_period):
            sp = step_rk4(tp, sp)
            sm = step_rk4(tm, sm)
            tp += h
            tm += h
        M[:, j] = (sp - sm) / (2.0 * eps)

    eigvals = np.linalg.eigvals(M)
    mods = np.sort(np.abs(eigvals))[::-1]
    t_orb = t + np.arange(steps_per_period + 1) * h
    ref_orb = np.column_stack([R * np.cos(W * t_orb), R * np.sin(W * t_orb)])
    rms_track_err = float(np.sqrt(np.mean(np.sum((orbit[:, :2] - ref_orb) ** 2, axis=1))))

    return {
        "floquet_multipliers": eigvals,
        "floquet_moduli": mods.tolist(),
        "max_floquet_modulus": float(mods[0]),
        "max_floquet_exponent": float(np.log(max(mods[0], 1e-12)) / T),
        "saturation_fraction": float(sat_frac),
        "max_authority_margin": float(max_mu),
        "rms_tracking_error": rms_track_err,
        "orbit": orbit,
    }
