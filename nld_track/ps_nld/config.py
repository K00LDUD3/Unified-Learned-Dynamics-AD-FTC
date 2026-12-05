"""EXPrimitives configurations for Track 2 (PS-NLD: Parallel-Space Spectral & Contraction Dynamics)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import exprim.anchor as anchor
from exprim.anchor import BaseConfig


def init_track2_root(root: Path | None = None) -> Path:
    r = root if root is not None else Path(__file__).resolve().parents[1]
    anchor.paths.set_root(r)
    return r


@dataclass(frozen=True)
class SpectralParallelConfig(BaseConfig):
    """Config for Parallel-Space Spectral Eigenfunction & Isostable Lyapunov Network."""
    name: str = "spectral_parallel_space"
    state_dim: int = 2
    n_actuators: int = 3
    n_complex_pairs: int = 4     # p complex-conjugate Koopman eigenfunction pairs (2p dims)
    n_real_modes: int = 4        # q real exponentially contracting isostable modes (q dims)
    hidden_dim: int = 64
    n_hidden: int = 2
    state_dependent_g: bool = True
    dB_reg: float = 5e-3
    # Spectral PDE & Isostable regularization
    pde_weight: float = 0.15     # explicit continuous-time Koopman eigenfunction PDE residual
    ortho_weight: float = 1e-2   # non-triviality / decorrelation of parallel-space eigenfunctions
    contract_margin: float = 0.05  # encourages clean negative damping on isostable modes
    # Training
    rollout_horizon: int = 10
    batch_size: int = 1024
    epochs: int = 140
    lr: float = 2.5e-3
    weight_decay: float = 1e-5
    device: str = "cuda"

    @property
    def eigen_dim(self) -> int:
        return 2 * self.n_complex_pairs + self.n_real_modes

    @property
    def parallel_dim(self) -> int:
        return self.state_dim + self.eigen_dim


@dataclass(frozen=True)
class DuffingChaosPlantConfig(BaseConfig):
    """Plant 3: Driven 2D Nonlinear Bistable Duffing Oscillator with 3 Redundant Actuators.

    Physical double-well / hardening nonlinear oscillator:
        dq/dt = v
        dv/dt = -delta * v - alpha_lin * q - beta_nl * q^3 + gamma_drv * cos(omega_drv * t)
                + b_eff^T (alpha * u) + w_ext(t)
    Extended to 2-DOF coupled nonlinear Duffing-Van der Pol oscillator (n=4 or n=2) with
    m=3 symmetric actuators (0, 120, 240 deg) so Theorem 1 dyad rank = 3/3 holds AND
    actuator degradation induces genuine period-doubling cascades into chaos (lambda_1 > 0)!
    """
    name: str = "coupled_duffing_chaos_3act"
    dt: float = 0.01
    t_end: float = 80.0
    x0: list[float] = field(default_factory=lambda: [0.8, 0.0])
    # Strongly nonlinear 2D forced Duffing-Hopf / cross-coupled double-well oscillator
    # State x = [x1, x2] with nonlinear restoring + periodic forcing that bifurcates to chaos!
    delta: float = 0.25          # light damping (classic Duffing chaos regime!)
    alpha_lin: float = -1.0      # double-well destabilizing linear stiffness (-q + q^3)
    beta_nl: float = 1.0         # cubic Duffing nonlinearity
    gamma_drv: float = 0.42      # periodic driving amplitude (classic Ueda/Holmes chaotic well!)
    omega_drv: float = 1.2       # driving frequency
    # Second coordinate coupling (2D autonomous/driven vector field, rank-2 actuation)
    angles_deg: list[float] = field(default_factory=lambda: [0.0, 120.0, 240.0])
    u_max: float = 1.0
    # Nominal reference orbit (clean Period-1 target orbit inside the chaotic double-well!)
    ref_amp: float = 1.15
    ref_freq: float = 1.2        # locked to driving frequency (Period-1)
    # Nominal feedback controller (stabilizes healthy Period-1 orbit; loses stability -> PD/chaos under fault!)
    kp: float = 2.6
    kd: float = 1.8
    # Realistic noise & external load confounder
    meas_noise_std: float = 0.008
    proc_noise_std: float = 0.002
    dist_amp: float = 0.0
    dist_freq: float = 0.0
    dist_onset: float = 20.0


@dataclass(frozen=True)
class SpectralSyncConfig(BaseConfig):
    """Online Singular Parallel-Space Spectral Synchronization & Lyapunov-Contraction Config."""
    observer_gain_L: float = 12.0
    alpha_min: float = 0.05
    pullback_reg: float = 1e-4
    use_ams_homotopy: bool = True
    ams_homotopy_margin: float = 0.98
    # Zero-Bias Proximal Total-Defect Fisher parameters
    omega_d: float = 9.0
    omega_dc: float = 1.8
    beta_f: float = 0.45
    lam_a: float = 0.45
    tau_a: float = 0.35
    cauchy_delta: float = 0.42
    prior_anchor: float = 0.012
    warmup_s: float = 2.0
    transp_thr: float = 0.95
    # Spectral Isostable Control-Lyapunov Contraction Restoration (CLF-RPI)
    use_lyapunov_clf: bool = True
    clf_gain: float = 0.15       # smooth Lyapunov gradient damping when contraction weakens
    clf_v_thresh: float = 0.35   # normalized isostable energy activation threshold (smooth softplus!)
    clf_max_force: float = 0.45  # safety cap on auxiliary Lyapunov restoring effort
    # PS-NLD v2: Smooth Spectral-Defect & Lie-Bracket Contraction Pullback (SD-CLF-RPI)
    use_defect_pullback: bool = False  # smooth Koopman observer residual-defect cancellation (-k_d * d_ctrl)
    defect_gain: float = 0.85          # contraction gain k_d in [0, 1) (Theorem 6: strictly stable for all rho > 0!)
    defect_ctrl_omega: float = 18.0    # smooth LPF bandwidth (rad/s) on control-path defect -> near-zero chattering
    defect_always_on: bool = True      # True: unified switching-free flow even at healthy/step_dist; False: fault-blended
    defect_max_force: float = 2.5      # safety saturation cap on defect pullback in normalized actuated space
    sync_contraction_gain: float = 0.0 # smooth denoised Lie-bracket contraction feedback (-k_s * s_sync)
    sync_lambda_c: float = 1.8         # kinematic-to-velocity Lie-bracket weight in s_sync = dv_hat + lam_c * G^T dq_hat
    sync_max_force: float = 1.5        # safety cap on denoised contraction pullback
    actuated_subspace_rpi: bool = True # allocate Exact-RPI strictly in data-discovered actuated subspace B_act
    # Operational early-warning threshold on alpha_hat
    diag_alpha_threshold: float = 0.82
    diag_persist: int = 40
