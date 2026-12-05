"""Strictly typed EXPrimitives (exprim.anchor) configurations for SCAKD R&D."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import exprim.anchor as anchor
from exprim.anchor import BaseConfig


def init_project_root(root: Path | None = None) -> Path:
    r = root if root is not None else Path(__file__).resolve().parents[1]
    anchor.paths.set_root(r)
    return r


def validate_or_raise(cfg: BaseConfig) -> None:
    errors = cfg.validate()
    if errors:
        raise ValueError("Config validation failed:\n" + "\n".join(errors))


@dataclass(frozen=True)
class HopfPlantConfig(BaseConfig):
    name: str = "hopf_normal_form_pi"
    mu: float = 0.5
    omega: float = 1.0
    dt: float = 0.01
    t_end: float = 70.0
    x0: list[float] = field(default_factory=lambda: [0.2, 0.1])
    ref_freq: float = 1.0
    demand_fraction_of_healthy_ams: float = 0.65
    radius_override: float | None = None
    # Actuators
    angles_deg: list[float] = field(default_factory=lambda: [0.0, 120.0, 240.0])
    u_max: float = 1.0
    # Nominal PI + Feedforward controller (realistic feedback masking)
    kp: float = 4.0
    ki: float = 2.5
    integrator_clip: float = 1.5
    use_feedforward: bool = True
    # Realistic noise & disturbance
    meas_noise_std: float = 0.015
    proc_noise_std: float = 0.005
    dist_amp: float = 0.0
    dist_freq: float = 0.0
    dist_onset: float = 15.0

    def validate(self) -> list[str]:
        errors = super().validate()
        if self.dt <= 0:
            errors.append(f"dt must be > 0, got {self.dt}")
        if self.t_end <= 0:
            errors.append(f"t_end must be > 0, got {self.t_end}")
        if len(self.x0) != 2:
            errors.append(f"x0 must have 2 elements, got {len(self.x0)}")
        if self.u_max <= 0:
            errors.append(f"u_max must be > 0, got {self.u_max}")
        return errors


@dataclass(frozen=True)
class FaultConfig(BaseConfig):
    t_fault: float = 25.0
    ramp_time: float = 15.0
    degrade_channels: list[int] = field(default_factory=lambda: [0])
    target_alphas: list[float] = field(default_factory=lambda: [0.25])

    def validate(self) -> list[str]:
        errors = super().validate()
        if len(self.degrade_channels) != len(self.target_alphas):
            errors.append("degrade_channels and target_alphas must have same length")
        for a in self.target_alphas:
            if not (0.0 < a <= 1.0):
                errors.append(f"alpha must be in (0, 1], got {a}")
        return errors


@dataclass(frozen=True)
class KoopmanModelConfig(BaseConfig):
    name: str = "control_affine_koopman"
    state_dim: int = 2
    n_actuators: int = 3
    lift_dim: int = 10  # total z_dim = state_dim + lift_dim
    hidden_dim: int = 64
    n_hidden: int = 2
    state_dependent_g: bool = True
    use_quadratic_u: bool = False
    dB_reg: float = 5e-3
    # Training
    n_train_trajs: int = 24
    train_t_end: float = 25.0
    rollout_horizon: int = 10
    batch_size: int = 256
    epochs: int = 150
    lr: float = 2e-3
    weight_decay: float = 1e-5
    spectral_reg: float = 1e-3
    device: str = "cuda"


@dataclass(frozen=True)
class SyncFlowConfig(BaseConfig):
    # Fast observer gain L, slow parameter gain gamma_alpha, disturbance gain gamma_w
    observer_gain_L: float = 8.0
    gamma_alpha: float = 1.8
    gamma_w: float = 2.0
    sigma_w: float = 0.05
    alpha_min: float = 0.05
    alpha_leak: float = 0.0
    use_disturbance_observer: bool = True
    # Singular pullback allocation parameters
    pullback_reg: float = 1e-4
    barrier_power: float = 1.0  # W_i = (1 / alpha_hat_i)^p * barrier
    use_ams_homotopy: bool = True
    ams_homotopy_margin: float = 0.94
    # Operational early-warning threshold on alpha_hat drop
    diag_alpha_threshold: float = 0.92
    diag_persist: int = 10
    # Iteration 11 (SCAKD-PF): Zero-Bias Proximal Total-Defect Fisher Factorization
    # Single switching-free continuous-time ODE that algebraically decouples DC/step
    # confounders from oscillatory actuator faults with zero ridge bias & 2x faster CPU!
    use_proximal_fisher: bool = False
    pf_omega_d: float = 8.0
    pf_omega_dc: float = 1.8
    pf_beta_f: float = 0.45
    pf_lam_a: float = 0.45
    pf_tau_a: float = 0.40
    pf_cauchy_delta: float = 0.40
    pf_prior_anchor: float = 0.012
    pf_warmup_s: float = 2.0
    pf_transp_thr: float = 0.95


@dataclass(frozen=True)
class ExperimentConfig(BaseConfig):
    name: str = "scakd_experiment"
    seed: int = 42
    output_dir: str = "runs"
    plant: HopfPlantConfig = field(default_factory=HopfPlantConfig)
    fault: FaultConfig = field(default_factory=FaultConfig)
    model: KoopmanModelConfig = field(default_factory=KoopmanModelConfig)
    sync: SyncFlowConfig = field(default_factory=SyncFlowConfig)
