"""Closed-loop nonlinear physical plants with realistic noise, disturbances,
PI feedback masking, actuator saturation, and online control hooks.
"""
from __future__ import annotations

from typing import Callable
import numpy as np

from .config import FaultConfig, HopfPlantConfig
from .geometry import ams_inradius, authority_margin, build_effectiveness_matrix


def solve_hopf_reference_radius(cfg: HopfPlantConfig) -> float:
    if cfg.radius_override is not None:
        return float(cfg.radius_override)
    B = build_effectiveness_matrix(cfg.angles_deg)
    alpha_h = np.ones(B.shape[1])
    r_worst = ams_inradius(B, alpha_h, cfg.u_max)
    target = cfg.demand_fraction_of_healthy_ams * r_worst
    mu = cfg.mu
    Rs = np.linspace(0.05, 5.0, 5000)
    # For W == omega, ||v_ff|| = |(R^2 - mu)*R|; include general W != omega too
    dw = cfg.ref_freq - cfg.omega
    demands = np.sqrt(((Rs**2 - mu) * Rs) ** 2 + (dw * Rs) ** 2)
    return float(Rs[int(np.argmin(np.abs(demands - target)))])


def build_alpha_schedule(n_act: int, fault: FaultConfig | None):
    alpha_h = np.ones(n_act, dtype=float)
    if fault is None:
        return lambda t: alpha_h.copy(), alpha_h.copy()
    alpha_deg = alpha_h.copy()
    for ch, val in zip(fault.degrade_channels, fault.target_alphas):
        alpha_deg[ch] = float(val)
    t_f = fault.t_fault
    ramp = fault.ramp_time

    def alpha_of_t(t: float) -> np.ndarray:
        if t < t_f:
            return alpha_h.copy()
        if ramp <= 0.0:
            return alpha_deg.copy()
        s = min(1.0, (t - t_f) / ramp)
        return alpha_h + (alpha_deg - alpha_h) * s

    return alpha_of_t, alpha_deg


def hopf_drift(x: np.ndarray, mu: float, omega: float) -> np.ndarray:
    r2 = x[0] * x[0] + x[1] * x[1]
    return np.array([
        mu * x[0] - omega * x[1] - x[0] * r2,
        omega * x[0] + mu * x[1] - x[1] * r2,
    ], dtype=float)


def hopf_reference(t: float, R: float, W: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(W * t), np.sin(W * t)
    x_r = np.array([R * c, R * s], dtype=float)
    dx_r = np.array([-R * W * s, R * W * c], dtype=float)
    return x_r, dx_r


def simulate_hopf(
    cfg: HopfPlantConfig,
    fault: FaultConfig | None = None,
    seed: int = 42,
    control_hook: Callable | None = None,
    extra_dist_fn: Callable[[float], np.ndarray] | None = None,
    x0_override: np.ndarray | None = None,
    t_end_override: float | None = None,
    u_override_fn: Callable[[float, np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Simulate the 2D Hopf normal form with PI+FF nominal controller,
    3 partially redundant saturating actuators, measurement & process noise,
    external disturbances, and an optional online closed-loop control hook.

    control_hook signature (called each timestep):
        u_cmd, diag_dict = control_hook(t, dt, y_meas, x_ref, v_base, u_base)
    """
    rng = np.random.default_rng(seed)
    B = build_effectiveness_matrix(cfg.angles_deg)
    n_act = B.shape[1]
    B_nom_pinv = np.linalg.pinv(B)
    R = solve_hopf_reference_radius(cfg)
    W = cfg.ref_freq
    dt = cfg.dt
    t_end = t_end_override if t_end_override is not None else cfg.t_end
    t_arr = np.arange(0.0, t_end, dt)
    T = len(t_arr)

    alpha_of_t, alpha_deg = build_alpha_schedule(n_act, fault)

    X = np.zeros((T, 2))
    Y = np.zeros((T, 2))
    X_ref = np.zeros((T, 2))
    V_base = np.zeros((T, 2))
    U_base = np.zeros((T, n_act))
    U_cmd = np.zeros((T, n_act))
    V_act = np.zeros((T, 2))
    Margin_base = np.zeros(T)
    Margin_cmd = np.zeros(T)
    Sat_ratio = np.zeros(T)
    Alpha_traj = np.zeros((T, n_act))
    Dist_traj = np.zeros((T, 2))
    E_int_traj = np.zeros((T, 2))
    diag_records: list[dict] = []

    x = np.asarray(cfg.x0 if x0_override is None else x0_override, dtype=float).copy()
    e_int = np.zeros(2, dtype=float)
    sqrt_dt = np.sqrt(dt)

    def external_dist(t_now: float) -> np.ndarray:
        d = np.zeros(2, dtype=float)
        if cfg.dist_amp > 0.0 and t_now >= cfg.dist_onset:
            if cfg.dist_freq == 0.0:
                d += np.array([cfg.dist_amp, 0.5 * cfg.dist_amp])
            else:
                d += cfg.dist_amp * np.array([
                    np.cos(cfg.dist_freq * (t_now - cfg.dist_onset)),
                    np.sin(cfg.dist_freq * (t_now - cfg.dist_onset)),
                ])
        if extra_dist_fn is not None:
            d += extra_dist_fn(t_now)
        return d

    for i in range(T):
        t = float(t_arr[i])
        alpha_t = alpha_of_t(t)
        x_r, dx_r = hopf_reference(t, R, W)
        y = x + rng.normal(0.0, cfg.meas_noise_std, size=2)

        # Nominal controller: exact feedforward + PI feedback on noisy measurement
        if cfg.use_feedforward:
            v_ff = dx_r - hopf_drift(x_r, cfg.mu, cfg.omega)
        else:
            v_ff = np.zeros(2)
        err = y - x_r
        v_base = v_ff - cfg.kp * err - cfg.ki * e_int
        u_base_raw = B_nom_pinv @ v_base
        u_base = np.clip(u_base_raw, -cfg.u_max, cfg.u_max)

        if u_override_fn is not None:
            u_cmd = np.clip(u_override_fn(t, y, u_base), -cfg.u_max, cfg.u_max)
            diag = {}
        elif control_hook is not None:
            u_cmd_raw, diag = control_hook(t, dt, y, x_r, v_base, u_base)
            u_cmd = np.clip(u_cmd_raw, -cfg.u_max, cfg.u_max)
        else:
            u_cmd = u_base
            diag = {}

        v_act = (B * alpha_t.reshape(1, -1)) @ u_cmd
        d_ext = external_dist(t)

        X[i] = x
        Y[i] = y
        X_ref[i] = x_r
        V_base[i] = v_base
        U_base[i] = u_base
        U_cmd[i] = u_cmd
        V_act[i] = v_act
        Margin_base[i] = authority_margin(v_base, B, alpha_t, cfg.u_max)
        Margin_cmd[i] = authority_margin(B @ u_cmd, B, alpha_t, cfg.u_max)
        Sat_ratio[i] = float(np.max(np.abs(u_cmd)) / cfg.u_max)
        Alpha_traj[i] = alpha_t
        Dist_traj[i] = d_ext
        E_int_traj[i] = e_int
        if diag:
            diag_records.append(diag)

        # Advance state via RK4 (holding u_cmd and d_ext over dt) + Euler-Maruyama process noise
        def f_step(x_s: np.ndarray) -> np.ndarray:
            return hopf_drift(x_s, cfg.mu, cfg.omega) + v_act + d_ext

        k1 = f_step(x)
        k2 = f_step(x + 0.5 * dt * k1)
        k3 = f_step(x + 0.5 * dt * k2)
        k4 = f_step(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if cfg.proc_noise_std > 0.0:
            x = x + rng.normal(0.0, cfg.proc_noise_std * sqrt_dt, size=2)

        # Conditional anti-windup on nominal integrator
        e_int = np.clip(e_int + dt * err, -cfg.integrator_clip, cfg.integrator_clip)

    return {
        "t": t_arr,
        "x": X,
        "y": Y,
        "x_ref": X_ref,
        "v_base": V_base,
        "u_base": U_base,
        "u_cmd": U_cmd,
        "v_act": V_act,
        "margin_base": Margin_base,
        "margin_cmd": Margin_cmd,
        "sat_ratio": Sat_ratio,
        "alpha_traj": Alpha_traj,
        "dist_traj": Dist_traj,
        "e_int": E_int_traj,
        "R": R,
        "B": B,
        "alpha_degraded": alpha_deg,
        "t_fault": fault.t_fault if fault is not None else t_end + 1.0,
        "diag_records": diag_records,
    }
