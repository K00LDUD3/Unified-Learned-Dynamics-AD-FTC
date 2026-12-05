"""Plant 2: 2-DOF (4-State) Nonlinear Unstable Active Magnetic Bearing (AMB) Rotor.

Physical model (dimensionless air-gap coordinates q = [q_x, q_y] / g_0,
control current u_i = i_i / I_0 in [-u_max, u_max], m=3 symmetric heteropolar coils):

    dq/dt = v
    dv/dt = sum_{i=1}^m kappa * ((1 + alpha_i * u_i)^2 / (1 - b_i^T q)^2) * b_i
            - c_damp * v + f_gravity + f_ext(t)

Key physical & NLD properties:
  1. Strictly autonomous nonlinear open-loop UNSTABLE plant:
     Linearizing around q = 0, u = 0 yields positive (destabilizing) magnetic
     stiffness +k_x q with k_x = 3 * kappa > 0 (runaway saddle pull into stator!).
  2. Genuinely state-dependent & non-affine actuation:
     Coil gain grows nonlinearly as 1 / (1 - b_i^T q)^2 and quadratically in (1 + alpha_i u_i)^2.
  3. Catastrophic basin-of-attraction collapse (touchdown/crash):
     If ||q(t)|| >= r_touchdown (auxiliary backup bearing clearance = 0.65 g_0),
     the rotor crashes!
  4. Precision spindle orbit tracking q_ref(t) = r_ref * [cos(W t), sin(W t)] under
     static radial gravity load f_gravity forces continuous rotating coil effort.
     Under coil degradation, blind nominal PID loses stability & crashes into the
     stator wall, whereas SCAKD detects, isolates, and prevents crash pre-boundary!
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np

from exprim.anchor import BaseConfig
from .config import FaultConfig
from .geometry import authority_margin, build_effectiveness_matrix
from .plants import build_alpha_schedule


@dataclass(frozen=True)
class AMBPlantConfig(BaseConfig):
    name: str = "nonlinear_amb_rotor_3pole"
    dt: float = 0.005
    t_end: float = 40.0
    x0: list[float] = field(default_factory=lambda: [0.22, 0.0, 0.0, 0.35])
    # Dimensionless AMB parameters
    kappa: float = 1.4           # open-loop negative stiffness k_x = 3*kappa = 4.2
    c_damp: float = 0.20         # aerodynamic / structural damping
    angles_deg: list[float] = field(default_factory=lambda: [0.0, 120.0, 240.0])
    u_max: float = 0.90          # |i_cmd / I_0| <= 0.90 (strictly unipolar 1 + u > 0)
    r_touchdown: float = 0.65    # auxiliary backup bearing touchdown radius
    # Precision spindle orbit reference & static radial gravity load
    ref_radius: float = 0.24
    ref_freq: float = 1.8
    gravity_load: list[float] = field(default_factory=lambda: [0.0, -0.35])
    # Nominal decentralized PID bearing controller (stabilizes open-loop unstable rotor)
    kp: float = 16.0
    kd: float = 6.5
    ki: float = 6.0
    integrator_clip: float = 1.5
    # Realistic eddy-current probe noise & process noise
    meas_noise_std: float = 0.006
    proc_noise_std: float = 0.003
    position_only_sensor: bool = False  # If True, NO velocity sensor exists anywhere in loop!
    # Optional external disturbance confounder
    dist_amp: float = 0.0
    dist_freq: float = 0.0
    dist_onset: float = 12.0


def amb_magnetic_force(q: np.ndarray, u_act: np.ndarray, B: np.ndarray, kappa: float) -> np.ndarray:
    """Exact nonlinear electromagnetic force sum_i kappa * (1 + u_i)^2 / (1 - b_i^T q)^2 * b_i."""
    gaps = np.maximum(1.0 - (B.T @ q), 0.05)
    currents = np.maximum(1.0 + u_act, 0.0)
    forces = kappa * (currents ** 2) / (gaps ** 2)
    return B @ forces


def amb_reference(t: float, r_ref: float, freq: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(freq * t), np.sin(freq * t)
    q_r = np.array([r_ref * c, r_ref * s], dtype=float)
    v_r = np.array([-r_ref * freq * s, r_ref * freq * c], dtype=float)
    return q_r, v_r


def simulate_amb(
    cfg: AMBPlantConfig,
    fault: FaultConfig | None = None,
    seed: int = 42,
    control_hook: Callable | None = None,
    x0_override: np.ndarray | None = None,
    t_end_override: float | None = None,
    u_override_fn: Callable[[float, np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Simulate the 4-state nonlinear unstable AMB rotor in closed loop."""
    rng = np.random.default_rng(seed)
    B = build_effectiveness_matrix(cfg.angles_deg)  # (2, m)
    n_act = B.shape[1]
    B_lin = 2.0 * cfg.kappa * B
    B_lin_pinv = np.linalg.pinv(B_lin)
    f_grav = np.asarray(cfg.gravity_load, dtype=float)

    dt = cfg.dt
    t_end = t_end_override if t_end_override is not None else cfg.t_end
    t_arr = np.arange(0.0, t_end, dt)
    T = len(t_arr)
    alpha_of_t, alpha_deg = build_alpha_schedule(n_act, fault)

    X = np.zeros((T, 4))
    Y = np.zeros((T, 4))
    X_ref = np.zeros((T, 4))
    V_base = np.zeros((T, 2))
    U_base = np.zeros((T, n_act))
    U_cmd = np.zeros((T, n_act))
    Margin_base = np.zeros(T)
    Sat_ratio = np.zeros(T)
    Alpha_traj = np.zeros((T, n_act))
    Rotor_r = np.zeros(T)
    diag_records: list[dict] = []

    x = np.asarray(cfg.x0 if x0_override is None else x0_override, dtype=float).copy()
    q_int = np.zeros(2, dtype=float)
    q_prev_meas = x[:2].copy()
    v_dirty = np.zeros(2, dtype=float)
    sqrt_dt = np.sqrt(dt)
    crashed = False
    crash_time: float | None = None

    def external_dist(t_now: float) -> np.ndarray:
        if cfg.dist_amp <= 0.0 or t_now < cfg.dist_onset:
            return np.zeros(2, dtype=float)
        if cfg.dist_freq == 0.0:
            return np.array([cfg.dist_amp, -0.5 * cfg.dist_amp], dtype=float)
        return cfg.dist_amp * np.array([
            np.cos(cfg.dist_freq * (t_now - cfg.dist_onset)),
            np.sin(cfg.dist_freq * (t_now - cfg.dist_onset)),
        ], dtype=float)

    for i in range(T):
        t = float(t_arr[i])
        alpha_t = alpha_of_t(t)
        q_r, v_r = amb_reference(t, cfg.ref_radius, cfg.ref_freq)
        a_r = -(cfg.ref_freq ** 2) * q_r

        if cfg.position_only_sensor:
            q_y = x[:2] + rng.normal(0.0, cfg.meas_noise_std, size=2)
            # Band-limited dirty derivative for nominal PID only (cutoff ~40 rad/s)
            alpha_filt = dt * 40.0 / (1.0 + dt * 40.0)
            if i > 0:
                v_dirty = (1.0 - alpha_filt) * v_dirty + alpha_filt * ((q_y - q_prev_meas) / dt)
            q_prev_meas = q_y.copy()
            v_y = v_dirty
            y = np.concatenate([q_y, np.zeros(2)])  # velocity channel zeroed: unavailable to SCAKD!
        else:
            noise_scale = np.array([
                cfg.meas_noise_std, cfg.meas_noise_std,
                cfg.meas_noise_std * 2.5, cfg.meas_noise_std * 2.5,
            ])
            y = x + rng.normal(0.0, noise_scale)
            q_y, v_y = y[:2], y[2:4]

        # Nominal linearized-model PID + gravity/orbit feedforward bearing controller
        # Cancels nominal linearized negative stiffness 3*kappa*q_r + tracks orbit
        f_ff = a_r - 3.0 * cfg.kappa * q_r + cfg.c_damp * v_r - f_grav
        f_base = f_ff - cfg.kp * (q_y - q_r) - cfg.kd * (v_y - v_r) - cfg.ki * q_int
        u_base = np.clip(B_lin_pinv @ f_base, -cfg.u_max, cfg.u_max)

        if u_override_fn is not None:
            u_cmd = np.clip(u_override_fn(t, y, u_base), -cfg.u_max, cfg.u_max)
            diag = {}
        elif control_hook is not None and not crashed:
            u_cmd_raw, diag = control_hook(t, dt, y, np.concatenate([q_r, v_r]), f_base, u_base)
            u_cmd = np.clip(u_cmd_raw, -cfg.u_max, cfg.u_max)
        else:
            u_cmd = u_base
            diag = {}

        u_act = alpha_t * u_cmd
        f_d = external_dist(t)

        X[i] = x
        Y[i] = y
        X_ref[i] = np.concatenate([q_r, v_r])
        V_base[i] = f_base
        U_base[i] = u_base
        U_cmd[i] = u_cmd
        Margin_base[i] = authority_margin(f_base, B_lin, alpha_t, cfg.u_max)
        Sat_ratio[i] = float(np.max(np.abs(u_cmd)) / cfg.u_max)
        Alpha_traj[i] = alpha_t
        Rotor_r[i] = float(np.linalg.norm(x[:2]))
        if diag:
            diag_records.append(diag)

        if not crashed and Rotor_r[i] >= cfg.r_touchdown:
            crashed = True
            crash_time = t

        if crashed:
            r_now = max(float(np.linalg.norm(x[:2])), 1e-8)
            x[:2] = (cfg.r_touchdown / r_now) * x[:2]
            x[2:4] = 0.0
            continue

        def rhs(xs: np.ndarray) -> np.ndarray:
            q_s, v_s = xs[:2], xs[2:4]
            f_mag = amb_magnetic_force(q_s, u_act, B, cfg.kappa)
            acc = f_mag - cfg.c_damp * v_s + f_grav + f_d
            return np.concatenate([v_s, acc])

        k1 = rhs(x)
        k2 = rhs(x + 0.5 * dt * k1)
        k3 = rhs(x + 0.5 * dt * k2)
        k4 = rhs(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if cfg.proc_noise_std > 0.0:
            x[2:4] = x[2:4] + rng.normal(0.0, cfg.proc_noise_std * sqrt_dt, size=2)

        q_int = np.clip(q_int + dt * (q_y - q_r), -cfg.integrator_clip, cfg.integrator_clip)

    return {
        "t": t_arr,
        "x": X,
        "y": Y,
        "x_ref": X_ref,
        "v_base": V_base,
        "u_base": U_base,
        "u_cmd": U_cmd,
        "margin_base": Margin_base,
        "sat_ratio": Sat_ratio,
        "alpha_traj": Alpha_traj,
        "rotor_r": Rotor_r,
        "crashed": crashed,
        "crash_time": crash_time,
        "B_lin": B_lin,
        "t_fault": fault.t_fault if fault is not None else t_end + 1.0,
        "diag_records": diag_records,
    }
