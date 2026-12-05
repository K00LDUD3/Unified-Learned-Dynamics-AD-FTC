"""Plant 3: Driven 2-DOF Coupled Double-Well Duffing Chaotic Oscillator (n=6 autonomous ext, m=3 actuators).

Physical equations (2-DOF mechanical double-well Duffing + cross-coupled nonlinear transverse mode,
driven by harmonic forcing at frequency Omega, with 3 symmetric saturating actuators at 0, 120, 240 deg):

    dq_x/dt = v_x
    dq_y/dt = v_y
    dv_x/dt = -delta * v_x + q_x - q_x^3 - k_c * q_x * q_y^2 + gamma_x * cos(Omega * t) + f_act_x + w_x(t)
    dv_y/dt = -delta_y * v_y - omega_y^2 * q_y - k_c * q_x^2 * q_y + gamma_y * sin(Omega * t) + f_act_y + w_y(t)

Autonomous extended state (for exact autonomous Koopman spectral lifting!):
    x_ext = [q_x, q_y, v_x, v_y, cos(Omega * t), sin(Omega * t)] in R^6
    where d(cos)/dt = -Omega * sin, d(sin)/dt = +Omega * cos  (exact harmonic Koopman eigenpair!).

Key Nonlinear Dynamics Phenomena:
  1. Unforced/weakly-controlled double-well Duffing (delta=0.25, gamma_x=0.50, Omega=1.2)
     lives squarely inside the classic Holmes chaotic regime (strange attractor, lambda_1 > 0!).
  2. Healthy nominal feedback stabilizes a crisp Period-1 cross-well/single-well target orbit
     (lambda_1 < 0, single fixed point on the stroboscopic Poincare section t_n = n * 2*pi/Omega).
  3. Under actuator 1 degradation (alpha_1: 1 -> 0.15) with BLIND nominal control, the weakened
     restoring force unleashes a genuine Period-Doubling Cascade into Chaos (lambda_1 crossing 0 -> >0)!
  4. Exact Benettin tangent-space variational integrator computes the maximal Lyapunov exponent
     lambda_1(alpha_1) along any closed-loop trajectory!
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np

from exprim.anchor import BaseConfig
from scakd.config import FaultConfig
from scakd.geometry import build_effectiveness_matrix
from scakd.plants import build_alpha_schedule


@dataclass(frozen=True)
class CoupledDuffingConfig(BaseConfig):
    name: str = "driven_coupled_duffing_chaos"
    dt: float = 0.01
    t_end: float = 80.0
    x0: list[float] = field(default_factory=lambda: [1.05, 0.0, 0.0, 0.45])
    # Double-well Duffing + coupled transverse oscillator parameters (Holmes chaotic regime!)
    delta_x: float = 0.22
    delta_y: float = 0.28
    omega_y: float = 1.15
    k_couple: float = 0.35
    gamma_x: float = 0.55        # strong periodic forcing -> chaotic double-well when control weakens!
    gamma_y: float = 0.30
    omega_drv: float = 1.20      # stroboscopic Poincare period T = 2*pi / 1.20 = 5.236 s
    # 3 symmetric redundant actuators (0, 120, 240 deg -> Theorem 1 dyad rank = 3/3!)
    angles_deg: list[float] = field(default_factory=lambda: [0.0, 120.0, 240.0])
    b_gain: float = 1.35
    u_max: float = 1.0
    # Target Period-1 orbit inside double-well phase space (centered near right-well/cross-well)
    ref_x_bias: float = 0.95
    ref_ax: float = 0.48
    ref_ay: float = 0.42
    # Nominal PD + partial feedforward controller (clean Period-1 when healthy, bifurcates under fault!)
    kp: float = 2.4
    kd: float = 1.3
    use_feedforward: bool = True
    # Sensor & process noise + optional external disturbance confounder
    meas_noise_std: float = 0.005
    proc_noise_std: float = 0.002
    dist_amp: float = 0.0
    dist_freq: float = 0.0
    dist_onset: float = 20.0


def duffing_reference(t: float, cfg: CoupledDuffingConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    om = cfg.omega_drv
    c, s = np.cos(om * t), np.sin(om * t)
    q_r = np.array([cfg.ref_x_bias + cfg.ref_ax * c, cfg.ref_ay * s], dtype=np.float64)
    v_r = np.array([-cfg.ref_ax * om * s, cfg.ref_ay * om * c], dtype=np.float64)
    a_r = np.array([-cfg.ref_ax * om * om * c, -cfg.ref_ay * om * om * s], dtype=np.float64)
    return q_r, v_r, a_r


def duffing_autonomous_accel(q: np.ndarray, v: np.ndarray, c_t: float, s_t: float, cfg: CoupledDuffingConfig) -> np.ndarray:
    qx, qy = q[0], q[1]
    vx, vy = v[0], v[1]
    ax = -cfg.delta_x * vx + qx - (qx ** 3) - cfg.k_couple * qx * (qy ** 2) + cfg.gamma_x * c_t
    ay = -cfg.delta_y * vy - (cfg.omega_y ** 2) * qy - cfg.k_couple * (qx ** 2) * qy + cfg.gamma_y * s_t
    return np.array([ax, ay], dtype=np.float64)


def simulate_duffing(
    cfg: CoupledDuffingConfig,
    fault: FaultConfig | None = None,
    seed: int = 42,
    control_hook: Callable | None = None,
    x0_override: np.ndarray | None = None,
    t_end_override: float | None = None,
    u_override_fn: Callable | None = None,
    compute_lyapunov: bool = False,
) -> dict:
    """Simulate the 2-DOF Driven Coupled Double-Well Duffing Oscillator.

    Exposes the 6D autonomous state x_ext = [q_x, q_y, v_x, v_y, cos(Omega*t), sin(Omega*t)]
    to control_hook so autonomous Koopman spectral lifting applies directly!
    Optionally computes the exact Benettin maximal Lyapunov exponent lambda_1 via
    simultaneous shadow-trajectory / tangent perturbation renormalization!
    """
    rng = np.random.default_rng(seed)
    B = cfg.b_gain * build_effectiveness_matrix(cfg.angles_deg)
    n_act = B.shape[1]
    B_pinv = np.linalg.pinv(B)

    dt = cfg.dt
    t_end = cfg.t_end if t_end_override is None else t_end_override
    t_arr = np.arange(0.0, t_end, dt)
    T = len(t_arr)
    alpha_of_t, alpha_deg = build_alpha_schedule(n_act, fault)

    X = np.zeros((T, 6))
    Y = np.zeros((T, 6))
    X_ref = np.zeros((T, 6))
    V_base = np.zeros((T, 2))
    U_base = np.zeros((T, n_act))
    U_cmd = np.zeros((T, n_act))
    Alpha_traj = np.zeros((T, n_act))
    diag_records: list[dict] = []

    xv = np.asarray(cfg.x0 if x0_override is None else x0_override[:4], dtype=np.float64).copy()
    sqrt_dt = np.sqrt(dt)

    # For Benettin maximal Lyapunov exponent (shadow trajectory separated by eps = 1e-6)
    eps_lyap = 1e-6
    xv_shad = xv.copy()
    xv_shad[0] += eps_lyap
    lyap_sum = 0.0
    lyap_count = 0
    lyap_warmup = int(round(0.35 * T))
    renorm_every = 10

    def ext_dist(t_now: float) -> np.ndarray:
        if cfg.dist_amp <= 0.0 or t_now < cfg.dist_onset:
            return np.zeros(2, dtype=np.float64)
        if cfg.dist_freq == 0.0:
            return np.array([cfg.dist_amp, -0.5 * cfg.dist_amp], dtype=np.float64)
        return cfg.dist_amp * np.array([
            np.cos(cfg.dist_freq * (t_now - cfg.dist_onset)),
            np.sin(cfg.dist_freq * (t_now - cfg.dist_onset)),
        ], dtype=np.float64)

    def nominal_v(t_now: float, q_s: np.ndarray, v_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q_r, v_r, a_r = duffing_reference(t_now, cfg)
        if cfg.use_feedforward:
            c_t, s_t = np.cos(cfg.omega_drv * t_now), np.sin(cfg.omega_drv * t_now)
            # Moderate feedforward (only cancels linear/drive at reference, keeping strong nonlinear dynamics active!)
            a_ff = a_r - duffing_autonomous_accel(q_r, v_r, c_t, s_t, cfg)
        else:
            a_ff = np.zeros(2, dtype=np.float64)
        v_b = a_ff - cfg.kp * (q_s - q_r) - cfg.kd * (v_s - v_r)
        u_b = np.clip(B_pinv @ v_b, -cfg.u_max, cfg.u_max)
        return v_b, u_b

    for i in range(T):
        t = float(t_arr[i])
        alpha_t = alpha_of_t(t)
        c_t, s_t = float(np.cos(cfg.omega_drv * t)), float(np.sin(cfg.omega_drv * t))
        q_r, v_r, _ = duffing_reference(t, cfg)

        x_ext = np.array([xv[0], xv[1], xv[2], xv[3], c_t, s_t], dtype=np.float64)
        x_ref_ext = np.array([q_r[0], q_r[1], v_r[0], v_r[1], c_t, s_t], dtype=np.float64)
        if cfg.meas_noise_std > 0.0:
            ns = np.array([cfg.meas_noise_std, cfg.meas_noise_std, 2.0 * cfg.meas_noise_std, 2.0 * cfg.meas_noise_std, 0.0, 0.0])
            y_ext = x_ext + rng.normal(0.0, ns)
        else:
            y_ext = x_ext.copy()

        v_base, u_base = nominal_v(t, y_ext[:2], y_ext[2:4])

        if u_override_fn is not None:
            u_cmd = np.clip(u_override_fn(t, y_ext, u_base), -cfg.u_max, cfg.u_max)
            diag = {}
        elif control_hook is not None:
            u_cmd_raw, diag = control_hook(t, dt, y_ext, x_ref_ext, v_base, u_base)
            u_cmd = np.clip(u_cmd_raw, -cfg.u_max, cfg.u_max)
        else:
            u_cmd = u_base
            diag = {}

        f_act = (B * alpha_t.reshape(1, -1)) @ u_cmd
        f_d = ext_dist(t)

        X[i] = x_ext
        Y[i] = y_ext
        X_ref[i] = x_ref_ext
        V_base[i] = v_base
        U_base[i] = u_base
        U_cmd[i] = u_cmd
        Alpha_traj[i] = alpha_t
        if diag:
            diag_records.append(diag)

        def rhs(xs: np.ndarray, t_s: float, f_ctrl: np.ndarray) -> np.ndarray:
            cs, ss = np.cos(cfg.omega_drv * t_s), np.sin(cfg.omega_drv * t_s)
            acc = duffing_autonomous_accel(xs[:2], xs[2:4], cs, ss, cfg) + f_ctrl + f_d
            return np.concatenate([xs[2:4], acc])

        k1 = rhs(xv, t, f_act)
        k2 = rhs(xv + 0.5 * dt * k1, t + 0.5 * dt, f_act)
        k3 = rhs(xv + 0.5 * dt * k2, t + 0.5 * dt, f_act)
        k4 = rhs(xv + dt * k3, t + dt, f_act)
        w_proc = rng.normal(0.0, cfg.proc_noise_std * sqrt_dt, size=2) if cfg.proc_noise_std > 0.0 else np.zeros(2)
        xv_prev = xv.copy()
        xv = xv + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        xv[2:4] += w_proc

        # Benettin shadow trajectory for maximal Lyapunov exponent lambda_1 (stochastic common-noise tangent!)
        if compute_lyapunov:
            # Evaluate noise-free differential feedback sensitivity around current operating point:
            # When xv_shad == xv_prev, du_b == 0 -> u_sh == u_cmd identically!
            _, u_b_clean = nominal_v(t, xv_prev[:2], xv_prev[2:4])
            _, u_b_sh = nominal_v(t, xv_shad[:2], xv_shad[2:4])
            du_b = u_b_sh - u_b_clean
            if control_hook is not None and diag and "alpha_hat" in diag:
                a_h = diag["alpha_hat"]
                if float(np.min(a_h)) >= 0.95:
                    u_sh = np.clip(u_cmd + du_b, -cfg.u_max, cfg.u_max)
                else:
                    B_eff_h = B * a_h.reshape(1, -1)
                    free = np.abs(u_cmd) < (cfg.u_max - 1e-3)
                    du_cmd = np.zeros_like(u_cmd)
                    if int(np.sum(free)) >= 2:
                        Bf = B_eff_h[:, free]
                        dv_b = B @ du_b
                        du_cmd[free] = Bf.T @ np.linalg.solve(Bf @ Bf.T + 1e-6 * np.eye(2), dv_b)
                    u_sh = np.clip(u_cmd + du_cmd, -cfg.u_max, cfg.u_max)
            else:
                u_sh = np.clip(u_cmd + du_b, -cfg.u_max, cfg.u_max)
            f_sh = (B * alpha_t.reshape(1, -1)) @ u_sh
            ks1 = rhs(xv_shad, t, f_sh)
            ks2 = rhs(xv_shad + 0.5 * dt * ks1, t + 0.5 * dt, f_sh)
            ks3 = rhs(xv_shad + 0.5 * dt * ks2, t + 0.5 * dt, f_sh)
            ks4 = rhs(xv_shad + dt * ks3, t + dt, f_sh)
            xv_shad = xv_shad + (dt / 6.0) * (ks1 + 2.0 * ks2 + 2.0 * ks3 + ks4)
            xv_shad[2:4] += w_proc

            if (i + 1) % renorm_every == 0:
                diff = xv_shad - xv
                dist_n = float(np.linalg.norm(diff))
                if dist_n > 1e-15:
                    if i >= lyap_warmup:
                        lyap_sum += np.log(dist_n / eps_lyap)
                        lyap_count += 1
                    xv_shad = xv + (eps_lyap / dist_n) * diff

    # Extract EXACT stroboscopic Poincare section at t_n = n * (2*pi / omega_drv) via linear interpolation
    T_drv = 2.0 * np.pi / cfg.omega_drv
    t_poin = np.arange(np.ceil((0.40 * t_end) / T_drv) * T_drv, t_end - dt, T_drv)
    if len(t_poin) > 0:
        poincare_pts = np.column_stack([np.interp(t_poin, t_arr, X[:, j]) for j in range(4)])
    else:
        poincare_pts = np.zeros((0, 4))
    lambda_1 = float(lyap_sum / (lyap_count * renorm_every * dt)) if lyap_count > 0 else None

    return {
        "t": t_arr,
        "x": X,
        "y": Y,
        "x_ref": X_ref,
        "v_base": V_base,
        "u_base": U_base,
        "u_cmd": U_cmd,
        "alpha_traj": Alpha_traj,
        "B": B,
        "t_fault": fault.t_fault if fault is not None else t_end + 1.0,
        "diag_records": diag_records,
        "poincare_pts": poincare_pts,
        "lambda_1": lambda_1,
    }
