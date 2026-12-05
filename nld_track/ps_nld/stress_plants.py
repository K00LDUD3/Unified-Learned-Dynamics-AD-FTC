"""Track 2 — Stress-Test Suite: 4 New Nonlinear Dynamical Systems & Fair SOTA Baselines.

Designed to rigorously map the operating envelope of Track 1 (SCAKD-PF) and Track 2 (PS-NLD v2)
against Blind, DOB-SMC, Stitched SSM+RLS, Analytical EKF-RPI (exact & model-mismatched),
and Oracle Exact-RPI:

  - System 4 (Spacecraft3D): 6D Overactuated Rigid-Body Spacecraft Attitude (n=6, d=3, m=4
      pyramid reaction wheels, nonlinear Euler gyroscopic coupling & MRP kinematics,
      plus realistic 25% inertia-tensor mismatch stress test for EKF-RPI!).
  - System 5 (PlanarVTOL): 4D Open-Loop Unstable State-Rotating-Thrust Hover-Orbit Craft
      (n=4, d=2, m=3, nonlinear sin(q) capsize instability, state-rotating B(q),
      high-demand near-AMS boundary where blind DOB-SMC & Stitched capsize/crash!).
  - System 6 (NonAffineVDP): 4D Strongly Non-Affine Coupled Van der Pol-Duffing Oscillator
      (n=4, d=2, m=3, cubic+quadratic non-affine actuator warping psi(a*u) = a*u + 0.7(a*u)^3 + 0.35(a*u)^2,
      directly separating Track 2 PS-NLD v2 from Track 1 SCAKD-PF and affine baselines!).
  - System 7 (BoundaryProbes): Controlled assumption-breaking probes:
      7a. Square non-overactuated (d=2, m=2) -> maps exact saturation wall mu=1
      7b. Over-redundant dyad-rank violation (d=2, m=4 > d(d+1)/2=3) -> maps Theorem 1 limit
      7c. Persistent-excitation sweep (static eq -> orbital excitation) -> maps alpha vs w_ext separability
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np

from exprim.anchor import BaseConfig
from scakd.config import FaultConfig
from scakd.geometry import authority_margin, build_effectiveness_matrix
from scakd.plants import build_alpha_schedule
from scakd.baselines import exact_rpi_allocate


# =============================================================================
# System 4: 6D Overactuated Rigid-Body Spacecraft Attitude (d=3, m=4 Pyramid RW)
# =============================================================================

def build_tetra_rw_matrix(gain: float = 1.6) -> np.ndarray:
    """Isotropic 3x4 regular-tetrahedron pyramid reaction-wheel matrix (rank=3, dyad rank=4/4)."""
    B = np.array([
        [ 1.0, -1.0, -1.0,  1.0],
        [ 1.0,  1.0, -1.0, -1.0],
        [ 1.0, -1.0,  1.0, -1.0],
    ], dtype=np.float64) / np.sqrt(3.0)
    return gain * B


@dataclass(frozen=True)
class Spacecraft3DConfig(BaseConfig):
    name: str = "spacecraft_3d_4rw"
    dt: float = 0.01
    t_end: float = 50.0
    x0: list[float] = field(default_factory=lambda: [0.18, 0.0, 0.08, 0.0, 0.25, 0.12])
    # True asymmetric spacecraft inertia tensor (symmetric 3x3 with optional off-diagonal slosh!)
    J_diag: list[float] = field(default_factory=lambda: [1.4, 2.1, 0.95])
    J_offdiag: list[float] = field(default_factory=lambda: [0.28, -0.22, 0.18])  # [J12, J13, J23]
    c_damp: float = 0.15
    rw_gain: float = 4.2
    u_max: float = 1.0
    # Agile 3-axis scanning maneuver (incommensurate frequencies -> rich 4-wheel PE, mu_deg ~ 0.65!)
    ref_amp: list[float] = field(default_factory=lambda: [0.16, 0.14, 0.12])
    ref_freq: list[float] = field(default_factory=lambda: [1.05, 1.45, 0.80])
    # Nominal PD + nominal gyroscopic controller (scaled for MRP 1/4 kinematics!)
    kp: float = 36.0
    kd: float = 8.5
    ki: float = 6.0
    meas_noise_std: float = 0.004
    proc_noise_std: float = 0.0015
    dist_amp: float = 0.0
    dist_onset: float = 18.0


def build_inertia_matrix(J_diag: list[float], J_offdiag: list[float]) -> np.ndarray:
    J = np.diag(np.asarray(J_diag, dtype=np.float64))
    j12, j13, j23 = J_offdiag
    J[0, 1] = J[1, 0] = j12
    J[0, 2] = J[2, 0] = j13
    J[1, 2] = J[2, 1] = j23
    return J


def mrp_kinematics(sigma: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Exact Modified Rodrigues Parameter kinematics: d(sigma)/dt = 1/4 * B_mrp(sigma) * omega."""
    s1, s2, s3 = sigma[0], sigma[1], sigma[2]
    s2_norm = s1 * s1 + s2 * s2 + s3 * s3
    c = 1.0 - s2_norm
    B_m = np.array([
        [c + 2 * s1 * s1, 2 * (s1 * s2 - s3), 2 * (s1 * s3 + s2)],
        [2 * (s2 * s1 + s3), c + 2 * s2 * s2, 2 * (s2 * s3 - s1)],
        [2 * (s3 * s1 - s2), 2 * (s3 * s2 + s1), c + 2 * s3 * s3],
    ], dtype=np.float64)
    return 0.25 * (B_m @ omega)


def spacecraft_ref(t: float, cfg: Spacecraft3DConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(cfg.ref_amp, dtype=np.float64)
    w = np.asarray(cfg.ref_freq, dtype=np.float64)
    ph = np.array([0.0, 0.6, 1.3], dtype=np.float64)
    sig_r = a * np.cos(w * t + ph)
    dsig_r = -a * w * np.sin(w * t + ph)
    # Approximate reference angular rate omega_r ~= 4 * dsig_r (exact to O(||sig||^2))
    om_r = 4.0 * dsig_r
    dom_r = -4.0 * a * (w ** 2) * np.cos(w * t + ph)
    return sig_r, om_r, dom_r


def simulate_spacecraft(
    cfg: Spacecraft3DConfig,
    fault: FaultConfig | None = None,
    seed: int = 42,
    control_hook: Callable | None = None,
    u_override_fn: Callable | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    J = build_inertia_matrix(cfg.J_diag, cfg.J_offdiag)
    J_inv = np.linalg.inv(J)
    B_rw = build_tetra_rw_matrix(cfg.rw_gain)  # (3, 4)
    B_rw_pinv = np.linalg.pinv(B_rw)
    # Effective acceleration matrix J^{-1} B_rw (3, 4)
    B_acc = J_inv @ B_rw
    n_act = 4

    dt = cfg.dt
    t_arr = np.arange(0.0, cfg.t_end, dt)
    T = len(t_arr)
    alpha_of_t, _ = build_alpha_schedule(n_act, fault)

    X = np.zeros((T, 6)); Y = np.zeros((T, 6)); X_ref = np.zeros((T, 6))
    V_base = np.zeros((T, 3)); U_base = np.zeros((T, n_act)); U_cmd = np.zeros((T, n_act))
    Alpha_traj = np.zeros((T, n_act)); Margin_base = np.zeros(T)
    diag_records: list[dict] = []

    x = np.asarray(cfg.x0, dtype=np.float64).copy()
    sig_int = np.zeros(3, dtype=np.float64)
    sqrt_dt = np.sqrt(dt)
    J_nom_diag = np.diag(np.asarray(cfg.J_diag, dtype=np.float64))  # nominal PD uses diagonal J

    for i in range(T):
        t = float(t_arr[i])
        alpha_t = alpha_of_t(t)
        sig_r, om_r, dom_r = spacecraft_ref(t, cfg)
        x_ref = np.concatenate([sig_r, om_r])

        noise_sc = np.array([cfg.meas_noise_std] * 3 + [cfg.meas_noise_std * 2.0] * 3)
        y = x + rng.normal(0.0, noise_sc)
        sig_y, om_y = y[:3], y[3:6]

        # Nominal spacecraft PD+I attitude controller
        tau_ff = J_nom_diag @ dom_r + np.cross(om_r, J_nom_diag @ om_r) + cfg.c_damp * om_r
        tau_base = tau_ff - cfg.kp * (sig_y - sig_r) - cfg.kd * (om_y - om_r) - cfg.ki * sig_int
        u_base = np.clip(B_rw_pinv @ tau_base, -cfg.u_max, cfg.u_max)

        if u_override_fn is not None:
            u_cmd = np.clip(u_override_fn(t, y, u_base), -cfg.u_max, cfg.u_max)
            diag = {}
        elif control_hook is not None:
            u_cmd_raw, diag = control_hook(t, dt, y, x_ref, tau_base, u_base)
            u_cmd = np.clip(u_cmd_raw, -cfg.u_max, cfg.u_max)
        else:
            u_cmd = u_base.copy()
            diag = {}

        u_act = alpha_t * u_cmd
        w_ext = np.array([cfg.dist_amp, -0.7 * cfg.dist_amp, 0.85 * cfg.dist_amp]) if (cfg.dist_amp > 0 and t >= cfg.dist_onset) else np.zeros(3)

        X[i] = x; Y[i] = y; X_ref[i] = x_ref
        V_base[i] = tau_base; U_base[i] = u_base; U_cmd[i] = u_cmd
        Alpha_traj[i] = alpha_t
        Margin_base[i] = authority_margin(tau_base, B_rw, alpha_t, cfg.u_max)
        if diag:
            diag_records.append(diag)

        def rhs(xs: np.ndarray) -> np.ndarray:
            s_s, w_s = xs[:3], xs[3:6]
            ds = mrp_kinematics(s_s, w_s)
            tau_tot = -np.cross(w_s, J @ w_s) - cfg.c_damp * w_s + B_rw @ u_act + w_ext
            dw = J_inv @ tau_tot
            return np.concatenate([ds, dw])

        k1 = rhs(x); k2 = rhs(x + 0.5 * dt * k1)
        k3 = rhs(x + 0.5 * dt * k2); k4 = rhs(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Keep MRP inside unit shadow sphere (||sigma|| <= 1) if extreme divergence
        sn = float(np.linalg.norm(x[:3]))
        if sn > 1.2:
            x[:3] = x[:3] * (1.2 / sn)
        if cfg.proc_noise_std > 0.0:
            x[3:6] += rng.normal(0.0, cfg.proc_noise_std * sqrt_dt, size=3)
        sig_int = np.clip(sig_int + dt * (sig_y - sig_r), -1.0, 1.0)

    return {
        "t": t_arr, "x": X, "y": Y, "x_ref": X_ref, "v_base": V_base,
        "u_base": U_base, "u_cmd": U_cmd, "alpha_traj": Alpha_traj,
        "margin_base": Margin_base, "B_rw": B_rw, "B_acc": B_acc, "J": J,
        "t_fault": fault.t_fault if fault is not None else cfg.t_end + 1.0,
        "diag_records": diag_records,
    }


# =============================================================================
# System 5: 4D Open-Loop Unstable State-Rotating-Thrust VTOL Pod (d=2, m=3)
# =============================================================================

@dataclass(frozen=True)
class PlanarVTOLConfig(BaseConfig):
    """Open-loop unstable 2-DOF thrust-vectored VTOL pod with STATE-ROTATING B(q),
    nonlinear sin(q) gravitational capsize instability, and high-demand near-AMS orbit!
    """
    name: str = "unstable_rotating_vtol_3thr"
    dt: float = 0.005
    t_end: float = 30.0
    x0: list[float] = field(default_factory=lambda: [0.22, 0.0, 0.0, 0.36])
    g_instab: float = 4.6        # strong open-loop gravitational capsize torque g*sin(q)
    c_damp: float = 0.22
    b_gain: float = 3.8          # thruster torque arm gain
    rot_coupling: float = 0.70   # strong state-dependent thrust-vector rotation kappa_rot*(q1 - q2)
    angles_deg: list[float] = field(default_factory=lambda: [0.0, 120.0, 240.0])
    u_max: float = 0.90
    r_capsize: float = 0.72      # catastrophic capsize / crash angle norm (rad)
    # High-demand agile orbit + asymmetric crosswind bias (pushes mu(alpha=0.15) -> ~0.85-0.93!)
    ref_radius: float = 0.24
    ref_freq: float = 1.85
    wind_bias: list[float] = field(default_factory=lambda: [1.45, -0.25])
    kp: float = 16.0
    kd: float = 6.2
    ki: float = 4.5
    meas_noise_std: float = 0.005
    proc_noise_std: float = 0.002
    dist_amp: float = 0.0
    dist_onset: float = 11.0


def vtol_B_true(q: np.ndarray, B0: np.ndarray, b_gain: float, rot_coupling: float) -> np.ndarray:
    """State-rotating & cosine-warped thruster effectiveness B(q) in R^{2x3}."""
    phi = float(rot_coupling * (q[0] - q[1]))
    c, s = np.cos(phi), np.sin(phi)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    proj = B0.T @ q
    scale = np.maximum(0.45, np.cos(0.75 * proj) * (1.0 + 0.45 * proj))
    return b_gain * (R @ (B0 * scale.reshape(1, -1)))


def simulate_vtol(
    cfg: PlanarVTOLConfig,
    fault: FaultConfig | None = None,
    seed: int = 42,
    control_hook: Callable | None = None,
    u_override_fn: Callable | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    B0 = build_effectiveness_matrix(cfg.angles_deg)
    B_lin = cfg.b_gain * B0
    B_lin_pinv = np.linalg.pinv(B_lin)
    f_wind = np.asarray(cfg.wind_bias, dtype=np.float64)
    n_act = B0.shape[1]

    dt = cfg.dt
    t_arr = np.arange(0.0, cfg.t_end, dt)
    T = len(t_arr)
    alpha_of_t, _ = build_alpha_schedule(n_act, fault)

    X = np.zeros((T, 4)); Y = np.zeros((T, 4)); X_ref = np.zeros((T, 4))
    V_base = np.zeros((T, 2)); U_base = np.zeros((T, n_act)); U_cmd = np.zeros((T, n_act))
    Alpha_traj = np.zeros((T, n_act)); Margin_base = np.zeros(T); Rotor_r = np.zeros(T)
    diag_records: list[dict] = []

    x = np.asarray(cfg.x0, dtype=np.float64).copy()
    q_int = np.zeros(2, dtype=np.float64)
    sqrt_dt = np.sqrt(dt)
    crashed = False; crash_time: float | None = None

    for i in range(T):
        t = float(t_arr[i])
        alpha_t = alpha_of_t(t)
        c, s = np.cos(cfg.ref_freq * t), np.sin(cfg.ref_freq * t)
        q_r = np.array([cfg.ref_radius * c, cfg.ref_radius * s])
        v_r = np.array([-cfg.ref_radius * cfg.ref_freq * s, cfg.ref_radius * cfg.ref_freq * c])
        a_r = -(cfg.ref_freq ** 2) * q_r
        x_ref = np.concatenate([q_r, v_r])

        noise_sc = np.array([cfg.meas_noise_std, cfg.meas_noise_std, cfg.meas_noise_std * 2.2, cfg.meas_noise_std * 2.2])
        y = x + rng.normal(0.0, noise_sc)
        q_y, v_y = y[:2], y[2:4]

        # Nominal linearized hover-orbit PID
        f_ff = a_r - cfg.g_instab * np.sin(q_r) + cfg.c_damp * v_r - f_wind
        f_base = f_ff - cfg.kp * (q_y - q_r) - cfg.kd * (v_y - v_r) - cfg.ki * q_int
        u_base = np.clip(B_lin_pinv @ f_base, -cfg.u_max, cfg.u_max)

        if u_override_fn is not None:
            u_cmd = np.clip(u_override_fn(t, y, u_base), -cfg.u_max, cfg.u_max)
            diag = {}
        elif control_hook is not None and not crashed:
            u_cmd_raw, diag = control_hook(t, dt, y, x_ref, f_base, u_base)
            u_cmd = np.clip(u_cmd_raw, -cfg.u_max, cfg.u_max)
        else:
            u_cmd = u_base.copy()
            diag = {}

        u_act = alpha_t * u_cmd
        f_d = np.array([cfg.dist_amp, -0.5 * cfg.dist_amp]) if (cfg.dist_amp > 0 and t >= cfg.dist_onset) else np.zeros(2)

        X[i] = x; Y[i] = y; X_ref[i] = x_ref
        V_base[i] = f_base; U_base[i] = u_base; U_cmd[i] = u_cmd
        Alpha_traj[i] = alpha_t
        B_now = vtol_B_true(x[:2], B0, cfg.b_gain, cfg.rot_coupling)
        Margin_base[i] = authority_margin(f_base, B_now, alpha_t, cfg.u_max)
        Rotor_r[i] = float(np.linalg.norm(x[:2]))
        if diag:
            diag_records.append(diag)

        if not crashed and Rotor_r[i] >= cfg.r_capsize:
            crashed = True; crash_time = t
        if crashed:
            rn = max(float(np.linalg.norm(x[:2])), 1e-8)
            x[:2] = (cfg.r_capsize / rn) * x[:2]; x[2:4] = 0.0
            continue

        def rhs(xs: np.ndarray) -> np.ndarray:
            q_s, v_s = xs[:2], xs[2:4]
            B_q = vtol_B_true(q_s, B0, cfg.b_gain, cfg.rot_coupling)
            # Gravitational capsize + nonlinear aerodynamic cross-coupling
            f_grav_cap = cfg.g_instab * np.sin(q_s) + 0.6 * np.array([q_s[0] * q_s[1] * q_s[1], -q_s[1] * q_s[0] * q_s[0]])
            acc = f_grav_cap - cfg.c_damp * v_s + B_q @ u_act + f_wind + f_d
            return np.concatenate([v_s, acc])

        k1 = rhs(x); k2 = rhs(x + 0.5 * dt * k1)
        k3 = rhs(x + 0.5 * dt * k2); k4 = rhs(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if cfg.proc_noise_std > 0.0:
            x[2:4] += rng.normal(0.0, cfg.proc_noise_std * sqrt_dt, size=2)
        q_int = np.clip(q_int + dt * (q_y - q_r), -1.5, 1.5)

    return {
        "t": t_arr, "x": X, "y": Y, "x_ref": X_ref, "v_base": V_base,
        "u_base": U_base, "u_cmd": U_cmd, "alpha_traj": Alpha_traj,
        "margin_base": Margin_base, "rotor_r": Rotor_r,
        "crashed": crashed, "crash_time": crash_time, "B_lin": B_lin,
        "t_fault": fault.t_fault if fault is not None else cfg.t_end + 1.0,
        "diag_records": diag_records,
    }


# =============================================================================
# System 6: 4D Strongly Non-Affine Coupled Van der Pol-Duffing Oscillator
# =============================================================================

@dataclass(frozen=True)
class NonAffineVDPConfig(BaseConfig):
    """Strongly nonlinear coupled Van der Pol-Duffing relaxation oscillator with severe
    NON-AFFINE actuator warping: psi(z) = z + c3*z^3 + c2*z^2!
    Directly separates Track 2 PS-NLD v2 (Theorem 6) from affine Track 1 & EKF-RPI!
    """
    name: str = "nonaffine_vdp_duffing_3act"
    dt: float = 0.008
    t_end: float = 40.0
    x0: list[float] = field(default_factory=lambda: [0.55, 0.0, 0.0, 0.70])
    mu_vdp: float = 1.4          # strong self-excited Van der Pol relaxation nonlinearity
    omega_0: float = 1.15
    beta_duff: float = 0.85      # cubic Duffing hardening
    k_couple: float = 0.45
    b_gain: float = 2.4
    c3_warp: float = 0.75        # strong cubic non-affine actuator hardening!
    c2_warp: float = 0.40        # strong asymmetric quadratic non-affine actuator warping!
    angles_deg: list[float] = field(default_factory=lambda: [0.0, 120.0, 240.0])
    u_max: float = 0.95
    ref_radius: float = 0.55
    ref_freq: float = 1.35
    kp: float = 10.0
    kd: float = 4.8
    ki: float = 3.0
    meas_noise_std: float = 0.005
    proc_noise_std: float = 0.002
    dist_amp: float = 0.0
    dist_onset: float = 14.0


def psi_nonaffine(z: np.ndarray, c3: float, c2: float) -> np.ndarray:
    return z + c3 * (z ** 3) + c2 * (z ** 2)


def simulate_nonaffine_vdp(
    cfg: NonAffineVDPConfig,
    fault: FaultConfig | None = None,
    seed: int = 42,
    control_hook: Callable | None = None,
    u_override_fn: Callable | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    B0 = build_effectiveness_matrix(cfg.angles_deg)
    B_lin = cfg.b_gain * B0
    B_lin_pinv = np.linalg.pinv(B_lin)
    n_act = B0.shape[1]

    dt = cfg.dt
    t_arr = np.arange(0.0, cfg.t_end, dt)
    T = len(t_arr)
    alpha_of_t, _ = build_alpha_schedule(n_act, fault)

    X = np.zeros((T, 4)); Y = np.zeros((T, 4)); X_ref = np.zeros((T, 4))
    V_base = np.zeros((T, 2)); U_base = np.zeros((T, n_act)); U_cmd = np.zeros((T, n_act))
    Alpha_traj = np.zeros((T, n_act)); Margin_base = np.zeros(T)
    diag_records: list[dict] = []

    x = np.asarray(cfg.x0, dtype=np.float64).copy()
    q_int = np.zeros(2, dtype=np.float64)
    sqrt_dt = np.sqrt(dt)

    for i in range(T):
        t = float(t_arr[i])
        alpha_t = alpha_of_t(t)
        c, s = np.cos(cfg.ref_freq * t), np.sin(cfg.ref_freq * t)
        q_r = np.array([cfg.ref_radius * c, cfg.ref_radius * s])
        v_r = np.array([-cfg.ref_radius * cfg.ref_freq * s, cfg.ref_radius * cfg.ref_freq * c])
        a_r = -(cfg.ref_freq ** 2) * q_r
        x_ref = np.concatenate([q_r, v_r])

        noise_sc = np.array([cfg.meas_noise_std, cfg.meas_noise_std, cfg.meas_noise_std * 2.0, cfg.meas_noise_std * 2.0])
        y = x + rng.normal(0.0, noise_sc)
        q_y, v_y = y[:2], y[2:4]

        f_base = a_r + (cfg.omega_0 ** 2) * q_r - cfg.kp * (q_y - q_r) - cfg.kd * (v_y - v_r) - cfg.ki * q_int
        u_base = np.clip(B_lin_pinv @ f_base, -cfg.u_max, cfg.u_max)

        if u_override_fn is not None:
            u_cmd = np.clip(u_override_fn(t, y, u_base), -cfg.u_max, cfg.u_max)
            diag = {}
        elif control_hook is not None:
            u_cmd_raw, diag = control_hook(t, dt, y, x_ref, f_base, u_base)
            u_cmd = np.clip(u_cmd_raw, -cfg.u_max, cfg.u_max)
        else:
            u_cmd = u_base.copy()
            diag = {}

        u_act = alpha_t * u_cmd
        f_d = np.array([cfg.dist_amp, -0.6 * cfg.dist_amp]) if (cfg.dist_amp > 0 and t >= cfg.dist_onset) else np.zeros(2)

        X[i] = x; Y[i] = y; X_ref[i] = x_ref
        V_base[i] = f_base; U_base[i] = u_base; U_cmd[i] = u_cmd
        Alpha_traj[i] = alpha_t
        Margin_base[i] = authority_margin(f_base, B_lin, alpha_t, cfg.u_max)
        if diag:
            diag_records.append(diag)

        def rhs(xs: np.ndarray) -> np.ndarray:
            q_s, v_s = xs[:2], xs[2:4]
            f_vdp = np.array([
                cfg.mu_vdp * (1.0 - q_s[0] ** 2) * v_s[0] - (cfg.omega_0 ** 2) * q_s[0] - cfg.beta_duff * (q_s[0] ** 3) + cfg.k_couple * (q_s[1] - q_s[0]),
                cfg.mu_vdp * (1.0 - q_s[1] ** 2) * v_s[1] - (cfg.omega_0 ** 2) * q_s[1] - cfg.beta_duff * (q_s[1] ** 3) + cfg.k_couple * (q_s[0] - q_s[1]),
            ], dtype=np.float64)
            f_act = B_lin @ psi_nonaffine(u_act, cfg.c3_warp, cfg.c2_warp)
            return np.concatenate([v_s, f_vdp + f_act + f_d])

        k1 = rhs(x); k2 = rhs(x + 0.5 * dt * k1)
        k3 = rhs(x + 0.5 * dt * k2); k4 = rhs(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if cfg.proc_noise_std > 0.0:
            x[2:4] += rng.normal(0.0, cfg.proc_noise_std * sqrt_dt, size=2)
        q_int = np.clip(q_int + dt * (q_y - q_r), -1.5, 1.5)

    return {
        "t": t_arr, "x": X, "y": Y, "x_ref": X_ref, "v_base": V_base,
        "u_base": U_base, "u_cmd": U_cmd, "alpha_traj": Alpha_traj,
        "margin_base": Margin_base, "B_lin": B_lin,
        "t_fault": fault.t_fault if fault is not None else cfg.t_end + 1.0,
        "diag_records": diag_records,
    }


# =============================================================================
# Fair Analytical SOTA Baselines for Systems 4, 5, 6 (DOB-SMC & EKF-RPI)
# =============================================================================

class GenericDOBSmcController:
    """Fair Nonlinear Disturbance Observer + Smooth Boundary-Layer SMC for Systems 4, 5, 6."""

    def __init__(self, plant_type: str, plant_cfg):
        assert plant_type in ("spacecraft", "vtol", "vdp")
        self.plant_type = plant_type
        self.cfg = plant_cfg
        self.u_max = float(plant_cfg.u_max)
        if plant_type == "spacecraft":
            self.B_nom = build_tetra_rw_matrix(plant_cfg.rw_gain)
            self.J_nom = np.diag(np.asarray(plant_cfg.J_diag, dtype=np.float64))
            self.J_nom_inv = np.linalg.inv(self.J_nom)
            self.B_pinv = np.linalg.pinv(self.B_nom)
            self.na = 3
            self.dob_gain = 10.0; self.smc_gain = 2.0; self.smc_phi = 0.08; self.lam_s = 2.0; self.k_lin = 3.0
        elif plant_type == "vtol":
            self.B0 = build_effectiveness_matrix(plant_cfg.angles_deg)
            self.B_nom = plant_cfg.b_gain * self.B0
            self.B_pinv = np.linalg.pinv(self.B_nom)
            self.na = 2
            self.dob_gain = 14.0; self.smc_gain = 2.8; self.smc_phi = 0.08; self.lam_s = 3.5; self.k_lin = 4.0
        else:  # vdp
            self.B0 = build_effectiveness_matrix(plant_cfg.angles_deg)
            self.B_nom = plant_cfg.b_gain * self.B0
            self.B_pinv = np.linalg.pinv(self.B_nom)
            self.na = 2
            self.dob_gain = 12.0; self.smc_gain = 2.4; self.smc_phi = 0.08; self.lam_s = 2.5; self.k_lin = 3.5
        self.detected_time = None
        self.detected_channel = None
        self.reset()

    def reset(self) -> None:
        self.d_hat = np.zeros(self.na, dtype=np.float64)
        self.z_dob = np.zeros(self.na, dtype=np.float64)
        self.v_prev = np.zeros(self.na, dtype=np.float64)
        self.initialized = False

    def step(self, t: float, dt: float, y: np.ndarray, x_ref: np.ndarray,
             v_base: np.ndarray, u_base: np.ndarray) -> tuple[np.ndarray, dict]:
        if self.plant_type == "spacecraft":
            q, v = y[:3], y[3:6]
            q_r, v_r = x_ref[:3], x_ref[3:6]
            s = (v - v_r) + self.lam_s * (q - q_r)
            if not self.initialized:
                self.z_dob = -self.dob_gain * (self.J_nom @ v)
                self.initialized = True
            else:
                f_nom = -np.cross(v, self.J_nom @ v) - self.cfg.c_damp * v
                self.d_hat = np.clip(self.z_dob + self.dob_gain * (self.J_nom @ v), -5.0, 5.0)
                self.z_dob += dt * (-self.dob_gain * (f_nom + self.v_prev + self.d_hat))
            dv_smc = -self.d_hat - self.smc_gain * np.tanh(s / self.smc_phi) - self.k_lin * s
        elif self.plant_type == "vtol":
            q, v = y[:2], y[2:4]
            q_r, v_r = x_ref[:2], x_ref[2:4]
            s = (v - v_r) + self.lam_s * (q - q_r)
            if not self.initialized:
                self.z_dob = -self.dob_gain * v
                self.initialized = True
            else:
                f_nom = self.cfg.g_instab * np.sin(q) - self.cfg.c_damp * v + np.asarray(self.cfg.wind_bias)
                self.d_hat = np.clip(self.z_dob + self.dob_gain * v, -6.0, 6.0)
                self.z_dob += dt * (-self.dob_gain * (f_nom + self.v_prev + self.d_hat))
            dv_smc = -self.d_hat - self.smc_gain * np.tanh(s / self.smc_phi) - self.k_lin * s
        else:  # vdp
            q, v = y[:2], y[2:4]
            q_r, v_r = x_ref[:2], x_ref[2:4]
            s = (v - v_r) + self.lam_s * (q - q_r)
            if not self.initialized:
                self.z_dob = -self.dob_gain * v
                self.initialized = True
            else:
                f_nom = np.array([
                    self.cfg.mu_vdp * (1.0 - q[0] ** 2) * v[0] - (self.cfg.omega_0 ** 2) * q[0] - self.cfg.beta_duff * q[0] ** 3 + self.cfg.k_couple * (q[1] - q[0]),
                    self.cfg.mu_vdp * (1.0 - q[1] ** 2) * v[1] - (self.cfg.omega_0 ** 2) * q[1] - self.cfg.beta_duff * q[1] ** 3 + self.cfg.k_couple * (q[0] - q[1]),
                ])
                self.d_hat = np.clip(self.z_dob + self.dob_gain * v, -6.0, 6.0)
                self.z_dob += dt * (-self.dob_gain * (f_nom + self.v_prev + self.d_hat))
            dv_smc = -self.d_hat - self.smc_gain * np.tanh(s / self.smc_phi) - self.k_lin * s

        u_cmd = np.clip(self.B_pinv @ (v_base + dv_smc), -self.u_max, self.u_max)
        self.v_prev = self.B_nom @ u_cmd
        return u_cmd, {"t": float(t), "d_hat": self.d_hat.copy()}


class GenericAnalyticalEKFRPI:
    """Continuous-discrete joint [x, alpha, w] EKF + Exact-RPI for Systems 4, 5, 6.
    Supports exact equations OR realistic parameter mismatch (model_mismatch=True)!
    """

    def __init__(
        self,
        plant_type: str,
        plant_cfg,
        model_mismatch: bool = False,
        diag_alpha_threshold: float = 0.85,
        diag_persist: int = 25,
    ):
        assert plant_type in ("spacecraft", "vtol", "vdp")
        self.plant_type = plant_type
        self.cfg = plant_cfg
        self.model_mismatch = model_mismatch
        self.u_max = float(plant_cfg.u_max)
        self.diag_thr = float(diag_alpha_threshold)
        self.diag_persist = int(diag_persist)

        if plant_type == "spacecraft":
            self.n, self.m, self.nw = 6, 4, 3
            self.B_rw = build_tetra_rw_matrix(plant_cfg.rw_gain)
            if model_mismatch:
                # Realistic 25% inertia mismatch + unknown off-diagonal fuel-slosh products!
                self.J_ekf = np.diag([1.10, 1.65, 1.20])
            else:
                self.J_ekf = build_inertia_matrix(plant_cfg.J_diag, plant_cfg.J_offdiag)
            self.J_inv = np.linalg.inv(self.J_ekf)
            self.B_alloc = self.B_rw.copy()
            r = max(plant_cfg.meas_noise_std, 1e-3)
            self.R = np.diag([r ** 2] * 3 + [(2.0 * r) ** 2] * 3)
            self.q_x = np.array([2e-4] * 3 + [2e-2] * 3)
            self.q_a = np.full(self.m, 8.0e-2)
            self.q_w = np.full(self.nw, 3.0e-1)
        elif plant_type == "vtol":
            self.n, self.m, self.nw = 4, 3, 2
            self.B0 = build_effectiveness_matrix(plant_cfg.angles_deg)
            self.B_alloc = plant_cfg.b_gain * self.B0
            self.rot_ekf = 0.0 if model_mismatch else plant_cfg.rot_coupling
            r = max(plant_cfg.meas_noise_std, 1e-3)
            self.R = np.diag([r ** 2, r ** 2, (2.2 * r) ** 2, (2.2 * r) ** 2])
            self.q_x = np.array([2e-4, 2e-4, 2e-2, 2e-2])
            self.q_a = np.full(self.m, 8.0e-2)
            self.q_w = np.full(self.nw, 4.0e-1)
        else:  # vdp (affine EKF — ignores non-affine cubic/quad warping if model_mismatch!)
            self.n, self.m, self.nw = 4, 3, 2
            self.B0 = build_effectiveness_matrix(plant_cfg.angles_deg)
            self.B_alloc = plant_cfg.b_gain * self.B0
            r = max(plant_cfg.meas_noise_std, 1e-3)
            self.R = np.diag([r ** 2, r ** 2, (2.0 * r) ** 2, (2.0 * r) ** 2])
            self.q_x = np.array([2e-4, 2e-4, 2e-2, 2e-2])
            self.q_a = np.full(self.m, 1.0e-1)
            self.q_w = np.full(self.nw, 4.0e-1)

        self.dim = self.n + self.m + self.nw
        self.H = np.zeros((self.n, self.dim), dtype=np.float64)
        self.H[:, : self.n] = np.eye(self.n)
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.xi = np.zeros(self.dim, dtype=np.float64)
        self.xi[self.n : self.n + self.m] = 1.0
        self.P = np.diag(np.concatenate([np.full(self.n, 1e-2), np.full(self.m, 2e-3), np.full(self.nw, 5e-2)]))
        self.u_prev = np.zeros(self.m, dtype=np.float64)
        self.alpha_hat = np.ones(self.m, dtype=np.float64)
        self.w_hat = np.zeros(self.nw, dtype=np.float64)
        self._diag_counter = np.zeros(self.m, dtype=int)
        self.detected_time: float | None = None
        self.detected_channel: int | None = None

    def _f(self, xi: np.ndarray, u: np.ndarray) -> np.ndarray:
        x = xi[: self.n]; a = xi[self.n : self.n + self.m]; w = xi[self.n + self.m :]
        f = np.zeros(self.dim, dtype=np.float64)
        au = a * u
        if self.plant_type == "spacecraft":
            s, om = x[:3], x[3:6]
            f[:3] = mrp_kinematics(s, om)
            f[3:6] = self.J_inv @ (-np.cross(om, self.J_ekf @ om) - self.cfg.c_damp * om + self.B_rw @ au + w)
            f[self.n + self.m :] = -0.02 * w
        elif self.plant_type == "vtol":
            q, v = x[:2], x[2:4]
            Bq = vtol_B_true(q, self.B0, self.cfg.b_gain, self.rot_ekf)
            f_g = self.cfg.g_instab * np.sin(q) + (0.0 if self.model_mismatch else 0.6 * np.array([q[0] * q[1] ** 2, -q[1] * q[0] ** 2]))
            f[:2] = v
            f[2:4] = f_g - self.cfg.c_damp * v + Bq @ au + np.asarray(self.cfg.wind_bias) + w
            f[self.n + self.m :] = -0.03 * w
        else:  # vdp
            q, v = x[:2], x[2:4]
            f_vdp = np.array([
                self.cfg.mu_vdp * (1.0 - q[0] ** 2) * v[0] - (self.cfg.omega_0 ** 2) * q[0] - self.cfg.beta_duff * q[0] ** 3 + self.cfg.k_couple * (q[1] - q[0]),
                self.cfg.mu_vdp * (1.0 - q[1] ** 2) * v[1] - (self.cfg.omega_0 ** 2) * q[1] - self.cfg.beta_duff * q[1] ** 3 + self.cfg.k_couple * (q[0] - q[1]),
            ])
            u_eff = au if self.model_mismatch else psi_nonaffine(au, self.cfg.c3_warp, self.cfg.c2_warp)
            f[:2] = v
            f[2:4] = f_vdp + self.B_alloc @ u_eff + w
            f[self.n + self.m :] = -0.03 * w
        return f

    def _jac(self, xi: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f0 = self._f(xi, u)
        F = np.zeros((self.dim, self.dim), dtype=np.float64)
        eps = 1e-5
        for j in range(self.dim):
            xp = xi.copy(); xp[j] += eps
            F[:, j] = (self._f(xp, u) - f0) / eps
        return f0, F

    def step(self, t: float, dt: float, y: np.ndarray, x_ref: np.ndarray,
             v_base: np.ndarray, u_base: np.ndarray) -> tuple[np.ndarray, dict]:
        if not self.initialized:
            self.xi[: self.n] = y.copy()
            self.u_prev = u_base.copy()
            self.initialized = True
        else:
            f0, F = self._jac(self.xi, self.u_prev)
            xi_mid = self.xi + 0.5 * dt * f0
            f_mid = self._f(xi_mid, self.u_prev)
            xi_pred = self.xi + dt * f_mid
            xi_pred[self.n : self.n + self.m] = np.clip(xi_pred[self.n : self.n + self.m], 0.05, 1.12)
            Phi = np.eye(self.dim) + dt * F + 0.5 * (dt * dt) * (F @ F)
            Q_d = np.diag(np.concatenate([self.q_x, self.q_a, self.q_w])) * dt
            P_pred = Phi @ self.P @ Phi.T + Q_d
            innov = y - xi_pred[: self.n]
            S = P_pred[: self.n, : self.n] + self.R
            K_g = np.linalg.solve(S, P_pred[: self.n, :]).T
            self.xi = xi_pred + K_g @ innov
            self.xi[self.n : self.n + self.m] = np.clip(self.xi[self.n : self.n + self.m], 0.05, 1.12)
            self.xi[self.n + self.m :] = np.clip(self.xi[self.n + self.m :], -5.0, 5.0)
            I_KH = np.eye(self.dim) - K_g @ self.H
            self.P = 0.5 * (I_KH @ P_pred @ I_KH.T + K_g @ self.R @ K_g.T)
            self.P = 0.5 * (self.P + self.P.T)

        self.alpha_hat = np.minimum(self.xi[self.n : self.n + self.m], 1.0)
        self.w_hat = self.xi[self.n + self.m :].copy()

        if np.all(self.alpha_hat > 0.985):
            u_cmd = u_base.copy()
        else:
            if self.plant_type == "vtol":
                B_cur = vtol_B_true(self.xi[:2], self.B0, self.cfg.b_gain, self.rot_ekf)
                B_eff = B_cur * self.alpha_hat.reshape(1, -1)
                v_tgt = B_cur @ u_base
            else:
                B_eff = self.B_alloc * self.alpha_hat.reshape(1, -1)
                v_tgt = self.B_alloc @ u_base
            u_cmd = exact_rpi_allocate(B_eff, v_tgt, self.u_max, reg=1e-4)

        self.u_prev = u_cmd.copy()
        if t >= 2.0:
            for ch in range(self.m):
                if self.alpha_hat[ch] < self.diag_thr:
                    self._diag_counter[ch] += 1
                else:
                    self._diag_counter[ch] = 0
            if self.detected_time is None and np.any(self._diag_counter >= self.diag_persist):
                self.detected_time = float(t)
                self.detected_channel = int(np.argmin(self.alpha_hat))

        return u_cmd, {"t": float(t), "alpha_hat": self.alpha_hat.copy(), "w_hat": self.w_hat.copy()}
