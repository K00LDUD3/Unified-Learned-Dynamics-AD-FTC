"""Fair, strong State-of-the-Art (SOTA) FTC & Detection Baselines for SCAKD Benchmarking.

Implements four complementary SOTA paradigms alongside Blind Nominal & Oracle Exact-RPI:
  1. AnalyticalEKFRPI (Model-Based SOTA):
       Continuous-discrete Extended Kalman Filter jointly estimating [x, alpha, w]
       using the EXACT analytical nonlinear plant equations (f(x), B(x)), coupled
       with Exact-RPI allocation. Strongest classical model-based benchmark.
  2. StitchedSSMRLSRPI (Data-Driven Stitched Two-Stage SOTA):
       Stage 1: Learned discrete neural autoencoder SSM (pure NumPy online) + Page CUSUM
                change-point detector calibrated on healthy telemetry.
       Stage 2: Triggered ON at CUSUM alarm -> online forgetting-factor RLS estimating
                effective actuator gains alpha_hat (plus disturbance) from filtered
                state-transition residuals, feeding Exact-RPI.
       Directly benchmarks singular unified SCAKD against sequential stitched pipelines.
  3. DOBSmcController (Robust Non-Isolating Control SOTA):
       High-bandwidth nonlinear Disturbance Observer (DOB) + smooth boundary-layer
       Sliding-Mode compensator added to nominal virtual effort and allocated via blind B+.
       Tests energy expenditure, chattering/TV, and premature saturation / AMB crash without isolation.
  4. OracleExactRPI (Theoretical Upper Bound):
       Exact analytical plant effectiveness + ground-truth alpha(t) + Exact-RPI.

Also provides standardized benchmark audit metrics covering detection latency, isolation,
false alarms, RMS/peak tracking, recovery time, control energy, peak power, total variation
(chattering), saturation fraction, crash rate, and CPU/memory footprint.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .amb_plant import AMBPlantConfig, amb_magnetic_force
from .config import HopfPlantConfig
from .geometry import build_effectiveness_matrix
from .plants import hopf_drift


# =============================================================================
# Shared Exact-RPI Allocator (identical geometry across Oracle, EKF, Stitched)
# =============================================================================

def exact_rpi_allocate(
    B_eff: np.ndarray,
    v_target: np.ndarray,
    u_max: float,
    reg: float = 1e-5,
) -> np.ndarray:
    """Exact Redistributed Pseudo-Inverse (Cascaded Generalized Inverse)."""
    n_dim, m_dim = B_eff.shape
    I_n = np.eye(n_dim, dtype=np.float64)
    v_rem = v_target.copy()
    u = np.zeros(m_dim, dtype=np.float64)
    free = np.ones(m_dim, dtype=bool)
    for _ in range(m_dim):
        idx = np.where(free)[0]
        if idx.size == 0:
            break
        Bf = B_eff[:, idx]
        gram = Bf @ Bf.T + reg * I_n
        u_free = Bf.T @ np.linalg.solve(gram, v_rem)
        if float(np.max(np.abs(u_free))) <= u_max + 1e-9:
            u[idx] = np.clip(u_free, -u_max, u_max)
            break
        wl = int(np.argmax(np.abs(u_free)))
        wc = int(idx[wl])
        u_sat = float(np.sign(u_free[wl]) * u_max)
        u[wc] = u_sat
        free[wc] = False
        v_rem = v_rem - B_eff[:, wc] * u_sat
    return np.clip(u, -u_max, u_max)


# =============================================================================
# 1. Oracle Exact-RPI (Theoretical Upper Bound)
# =============================================================================

class OracleExactRPIController:
    """Exact analytical B + ground-truth alpha(t) + Exact-RPI upper bound."""

    def __init__(self, B_nom: np.ndarray, alpha_fn, u_max: float):
        self.B_nom = np.asarray(B_nom, dtype=np.float64)
        self.alpha_fn = alpha_fn
        self.u_max = float(u_max)
        self.detected_time: float | None = None
        self.detected_channel: int | None = None

    def step(self, t: float, dt: float, y: np.ndarray, x_ref: np.ndarray,
             v_base: np.ndarray, u_base: np.ndarray) -> tuple[np.ndarray, dict]:
        a = self.alpha_fn(t)
        if np.all(a > 0.999):
            u_cmd = u_base.copy()
        else:
            B_eff = self.B_nom * a.reshape(1, -1)
            u_cmd = exact_rpi_allocate(B_eff, self.B_nom @ u_base, self.u_max, reg=1e-6)
        return u_cmd, {"t": float(t), "alpha_hat": a.copy()}


# =============================================================================
# 2. Model-Based SOTA: Analytical Extended Kalman Filter + Exact-RPI (EKF-RPI)
# =============================================================================

class AnalyticalEKFRPIController:
    """Joint state + actuator-effectiveness + disturbance EKF using EXACT analytical
    plant equations, coupled with Exact-RPI allocation.

    State vector xi = [x (n), alpha (m), w (n_w)] in R^{n + m + n_w}:
      - For Hopf (n=2, m=3, n_w=2): dx/dt = hopf_drift(x) + B (alpha * u) + w
      - For 4D AMB (n=4, m=3, n_w=2): dq/dt = v, dv/dt = f_mag(q, alpha*u) - c*v + f_grav + w
    """

    def __init__(
        self,
        plant_type: str,
        plant_cfg: HopfPlantConfig | AMBPlantConfig,
        diag_alpha_threshold: float = 0.88,
        diag_persist: int = 20,
    ):
        assert plant_type in ("hopf", "amb")
        self.plant_type = plant_type
        self.plant_cfg = plant_cfg
        self.B = build_effectiveness_matrix(plant_cfg.angles_deg)
        self.m = self.B.shape[1]
        self.u_max = float(plant_cfg.u_max)
        self.diag_alpha_threshold = float(diag_alpha_threshold)
        self.diag_persist = int(diag_persist)

        if plant_type == "hopf":
            self.n = 2
            self.nw = 2
            self.B_alloc = self.B.copy()
            # Measurement noise covariance R
            r_std = max(plant_cfg.meas_noise_std, 1e-3)
            self.R = np.eye(2) * (r_std ** 2)
            # Continuous process noise intensities Q_c (tuned for strong EKF tracking & 0% FA)
            self.q_x = np.array([2.5e-3, 2.5e-3])
            self.q_alpha = np.full(self.m, 4.5e-2)
            self.q_w = np.full(self.nw, 4.0e-1)
        else:
            self.n = 4
            self.nw = 2
            self.kappa = float(plant_cfg.kappa)
            self.c_damp = float(plant_cfg.c_damp)
            self.f_grav = np.asarray(plant_cfg.gravity_load, dtype=np.float64)
            self.B_alloc = 2.0 * self.kappa * self.B
            r_std = max(plant_cfg.meas_noise_std, 1e-3)
            self.R = np.diag([r_std ** 2, r_std ** 2, (2.5 * r_std) ** 2, (2.5 * r_std) ** 2])
            self.q_x = np.array([2e-4, 2e-4, 2e-2, 2e-2])
            self.q_alpha = np.full(self.m, 1.8e-2)
            self.q_w = np.full(self.nw, 6.0e-1)

        self.dim = self.n + self.m + self.nw
        self.H = np.zeros((self.n, self.dim), dtype=np.float64)
        self.H[:, : self.n] = np.eye(self.n)
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.xi = np.zeros(self.dim, dtype=np.float64)
        self.xi[self.n : self.n + self.m] = 1.0  # alpha_hat = 1
        self.P = np.diag(
            np.concatenate([
                np.full(self.n, 1e-2),
                np.full(self.m, 2e-3),
                np.full(self.nw, 5e-2),
            ])
        )
        self.u_prev = np.zeros(self.m, dtype=np.float64)
        self.alpha_hat = np.ones(self.m, dtype=np.float64)
        self.w_hat = np.zeros(self.nw, dtype=np.float64)
        self._diag_counter = np.zeros(self.m, dtype=int)
        self.detected_time: float | None = None
        self.detected_channel: int | None = None

    def _f_and_jac(self, xi: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = xi[: self.n]
        a = xi[self.n : self.n + self.m]
        w = xi[self.n + self.m :]
        f = np.zeros(self.dim, dtype=np.float64)
        F = np.zeros((self.dim, self.dim), dtype=np.float64)

        if self.plant_type == "hopf":
            mu = float(self.plant_cfg.mu)
            om = float(self.plant_cfg.omega)
            x1, x2 = x[0], x[1]
            r2 = x1 * x1 + x2 * x2
            f[:2] = hopf_drift(x, mu, om) + (self.B * a.reshape(1, -1)) @ u + w
            # df_x / dx
            F[0, 0] = mu - 3.0 * x1 * x1 - x2 * x2
            F[0, 1] = -om - 2.0 * x1 * x2
            F[1, 0] = om - 2.0 * x1 * x2
            F[1, 1] = mu - x1 * x1 - 3.0 * x2 * x2
            # df_x / dalpha
            F[:2, 2 : 2 + self.m] = self.B * u.reshape(1, -1)
            # df_x / dw
            F[:2, 2 + self.m :] = np.eye(2)
            # Small damping on w random walk
            f[2 + self.m :] = -0.02 * w
            F[2 + self.m :, 2 + self.m :] = -0.02 * np.eye(2)
        else:
            q, v = x[:2], x[2:4]
            au = a * u
            gaps = np.maximum(1.0 - (self.B.T @ q), 0.08)
            curr = np.maximum(1.0 + au, 0.0)
            f_i = self.kappa * (curr ** 2) / (gaps ** 2)
            f_mag = self.B @ f_i
            f[:2] = v
            f[2:4] = f_mag - self.c_damp * v + self.f_grav + w

            # df_q / dv = I
            F[:2, 2:4] = np.eye(2)
            # df_v / dq = sum_i 2*kappa*(1+au_i)^2 / gap_i^3 * b_i b_i^T
            df_dq_scale = 2.0 * self.kappa * (curr ** 2) / (gaps ** 3)
            F[2:4, :2] = (self.B * df_dq_scale.reshape(1, -1)) @ self.B.T
            # df_v / dv = -c_damp I
            F[2:4, 2:4] = -self.c_damp * np.eye(2)
            # df_v / dalpha_i = 2*kappa*(1+au_i)*u_i / gap_i^2 * b_i
            df_da_scale = 2.0 * self.kappa * curr * u / (gaps ** 2)
            F[2:4, 4 : 4 + self.m] = self.B * df_da_scale.reshape(1, -1)
            # df_v / dw = I
            F[2:4, 4 + self.m :] = np.eye(2)
            f[4 + self.m :] = -0.03 * w
            F[4 + self.m :, 4 + self.m :] = -0.03 * np.eye(2)

        return f, F

    def step(self, t: float, dt: float, y: np.ndarray, x_ref: np.ndarray,
             v_base: np.ndarray, u_base: np.ndarray) -> tuple[np.ndarray, dict]:
        if not self.initialized:
            self.xi[: self.n] = y.copy()
            self.u_prev = u_base.copy()
            self.initialized = True
        else:
            # EKF Predict using u_prev (applied during [t-dt, t])
            f0, F = self._f_and_jac(self.xi, self.u_prev)
            # RK2 midpoint state prediction
            xi_mid = self.xi + 0.5 * dt * f0
            f_mid, _ = self._f_and_jac(xi_mid, self.u_prev)
            xi_pred = self.xi + dt * f_mid
            xi_pred[self.n : self.n + self.m] = np.clip(xi_pred[self.n : self.n + self.m], 0.05, 1.12)

            Phi = np.eye(self.dim) + dt * F + 0.5 * (dt * dt) * (F @ F)
            Q_d = np.diag(np.concatenate([self.q_x, self.q_alpha, self.q_w])) * dt
            P_pred = Phi @ self.P @ Phi.T + Q_d

            # EKF Measurement Update
            innov = y - xi_pred[: self.n]
            S = P_pred[: self.n, : self.n] + self.R
            K_gain = np.linalg.solve(S, P_pred[: self.n, :]).T  # (dim, n)
            self.xi = xi_pred + K_gain @ innov
            self.xi[self.n : self.n + self.m] = np.clip(self.xi[self.n : self.n + self.m], 0.05, 1.12)
            self.xi[self.n + self.m :] = np.clip(self.xi[self.n + self.m :], -4.0, 4.0)
            I_KH = np.eye(self.dim) - K_gain @ self.H
            self.P = I_KH @ P_pred @ I_KH.T + K_gain @ self.R @ K_gain.T
            self.P = 0.5 * (self.P + self.P.T)

        self.alpha_hat = np.minimum(self.xi[self.n : self.n + self.m], 1.0)
        self.w_hat = self.xi[self.n + self.m :].copy()

        # Allocate via Exact-RPI (exact transparency when healthy)
        if np.all(self.alpha_hat > 0.985):
            u_cmd = u_base.copy()
        else:
            B_eff = self.B_alloc * self.alpha_hat.reshape(1, -1)
            u_cmd = exact_rpi_allocate(B_eff, self.B_alloc @ u_base, self.u_max, reg=1e-4)

        self.u_prev = u_cmd.copy()

        # Fault detection trigger
        for ch in range(self.m):
            if self.alpha_hat[ch] < self.diag_alpha_threshold:
                self._diag_counter[ch] += 1
            else:
                self._diag_counter[ch] = 0
        if self.detected_time is None and np.any(self._diag_counter >= self.diag_persist):
            self.detected_time = float(t)
            self.detected_channel = int(np.argmin(self.alpha_hat))

        return u_cmd, {
            "t": float(t),
            "alpha_hat": self.alpha_hat.copy(),
            "w_hat": self.w_hat.copy(),
        }


# =============================================================================
# 3. Data-Driven Two-Stage Stitched SOTA: Neural SSM + CUSUM -> RLS + Exact-RPI
# =============================================================================

class DiscreteBaselineSSM(nn.Module):
    """Standard discrete neural autoencoder SSM (same architecture family as misc/004 & Iter 2)."""

    def __init__(self, state_dim: int, input_dim: int, latent_dim: int | None = None, hidden: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.input_dim = input_dim
        self.latent_dim = state_dim if latent_dim is None else latent_dim
        self.enc = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, self.latent_dim),
        )
        self.dec = nn.Sequential(
            nn.Linear(self.latent_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, state_dim),
        )
        self.dyn = nn.Sequential(
            nn.Linear(self.latent_dim + input_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, self.latent_dim),
        )
        self.register_buffer("xm", torch.zeros(state_dim))
        self.register_buffer("xs", torch.ones(state_dim))
        self.register_buffer("um", torch.zeros(input_dim))
        self.register_buffer("us", torch.ones(input_dim))

    def set_stats(self, X: np.ndarray, U: np.ndarray, dev: torch.device) -> None:
        self.xm.copy_(torch.tensor(X.mean(0), dtype=torch.float32, device=dev))
        self.xs.copy_(torch.tensor(X.std(0) + 1e-6, dtype=torch.float32, device=dev))
        self.um.copy_(torch.tensor(U.mean(0), dtype=torch.float32, device=dev))
        self.us.copy_(torch.tensor(U.std(0) + 1e-6, dtype=torch.float32, device=dev))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc((x - self.xm) / self.xs)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z) * self.xs + self.xm

    def step(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.dyn(torch.cat([z, (u - self.um) / self.us], dim=-1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extract_numpy_weights(self) -> dict:
        def _extract(seq: nn.Sequential):
            return [
                (l.weight.detach().cpu().numpy().astype(np.float64),
                 l.bias.detach().cpu().numpy().astype(np.float64))
                for l in seq if isinstance(l, nn.Linear)
            ]
        return {
            "xm": self.xm.detach().cpu().numpy().astype(np.float64),
            "xs": self.xs.detach().cpu().numpy().astype(np.float64),
            "um": self.um.detach().cpu().numpy().astype(np.float64),
            "us": self.us.detach().cpu().numpy().astype(np.float64),
            "enc": _extract(self.enc),
            "dec": _extract(self.dec),
            "dyn": _extract(self.dyn),
        }


def _eval_tanh_mlp(x: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    h = x
    for idx, (W, b) in enumerate(layers):
        h = W @ h + b
        if idx < len(layers) - 1:
            h = np.tanh(h)
    return h


def train_discrete_ssm(
    trajs_X: list[np.ndarray],
    trajs_U: list[np.ndarray],
    device: torch.device,
    epochs: int = 60,
    hidden: int = 64,
) -> DiscreteBaselineSSM:
    """Train discrete autoencoder SSM on identical healthy telemetry."""
    X_t = torch.tensor(np.vstack([x[:-1] for x in trajs_X]), dtype=torch.float32, device=device)
    U_t = torch.tensor(np.vstack([u[:-1] for u in trajs_U]), dtype=torch.float32, device=device)
    X_n = torch.tensor(np.vstack([x[1:] for x in trajs_X]), dtype=torch.float32, device=device)
    model = DiscreteBaselineSSM(state_dim=X_t.shape[1], input_dim=U_t.shape[1], hidden=hidden).to(device)
    model.set_stats(X_t.cpu().numpy(), U_t.cpu().numpy(), device)
    n_tot = X_t.shape[0]
    bs = 1024
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    mse = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tot, device=device)
        for s in range(0, n_tot, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            z = model.encode(X_t[idx])
            zn = model.encode(X_n[idx])
            loss = mse(model.decode(z), X_t[idx]) + mse(model.step(z, U_t[idx]), zn)
            loss.backward()
            opt.step()
    model.eval()
    return model


def calibrate_ssm_cusum(
    ssm_weights: dict,
    healthy_Y: np.ndarray,
    healthy_U: np.ndarray,
    warmup: int = 100,
    k_sigma: float = 2.0,
    safety_mult: float = 1.35,
) -> dict:
    """Calibrate Stage-1 CUSUM drift k and alarm threshold h on a healthy trajectory."""
    errs = []
    z_prev = None
    for i in range(len(healthy_Y)):
        yn = (healthy_Y[i] - ssm_weights["xm"]) / ssm_weights["xs"]
        z = _eval_tanh_mlp(yn, ssm_weights["enc"])
        if z_prev is not None:
            un = (healthy_U[i - 1] - ssm_weights["um"]) / ssm_weights["us"]
            z_pred = _eval_tanh_mlp(np.concatenate([z_prev, un]), ssm_weights["dyn"])
            errs.append(float(np.linalg.norm(z - z_pred)))
        z_prev = z
    errs_arr = np.asarray(errs[warmup:], dtype=np.float64)
    mu_e = float(np.mean(errs_arr))
    sd_e = float(np.std(errs_arr) + 1e-6)
    drift_k = mu_e + k_sigma * sd_e

    # Compute max CUSUM excursion on healthy trajectory
    g = 0.0
    g_max = 0.0
    for e in errs_arr:
        g = max(0.0, g + (e - drift_k))
        if g > g_max:
            g_max = g
    thr_h = max(g_max * safety_mult, 12.0 * sd_e)
    return {"mu": mu_e, "sd": sd_e, "drift_k": drift_k, "thr_h": thr_h}


class StitchedSSMRLSRPIController:
    """Two-Stage Stitched Data-Driven FTC Pipeline (Stage 1 SSM+CUSUM -> Stage 2 RLS+Exact-RPI).

    Stage 1: Pure-NumPy discrete autoencoder SSM monitors 1-step latent prediction error
             with a Page CUSUM change-point detector.
    Stage 2: Remains DORMANT until CUSUM fires at t_sw. Once switched ON, activates an
             online forgetting-factor Recursive Least Squares (RLS) estimator on the
             filtered physical-space prediction residual (using a learned nominal healthy
             input matrix B_nom from healthy telemetry or finite-difference sensitivity of SSM)
             to estimate [alpha_hat, w_hat] and immediately reconfigure via Exact-RPI.
    """

    def __init__(
        self,
        ssm_model: DiscreteBaselineSSM,
        cusum_cfg: dict,
        B_nom_learned: np.ndarray,
        f_nom_fn,
        u_max: float,
        dt: float,
        rls_forgetting: float = 0.993,
        filt_alpha: float = 12.0,
    ):
        self.w = ssm_model.extract_numpy_weights()
        self.n = int(ssm_model.state_dim)
        self.m = int(ssm_model.input_dim)
        self.cusum_k = float(cusum_cfg["drift_k"])
        self.cusum_h = float(cusum_cfg["thr_h"])
        self.B_nom = np.asarray(B_nom_learned, dtype=np.float64)  # (n, m) in physical space
        self.f_nom_fn = f_nom_fn  # learned healthy drift f_hat(x) in physical space
        self.u_max = float(u_max)
        self.dt = float(dt)
        self.lam = float(rls_forgetting)
        self.filt_a = float(filt_alpha)
        self.p_dim = self.m + self.n  # [alpha (m), w (n)]
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.z_prev = None
        self.y_prev = None
        self.u_prev = np.zeros(self.m, dtype=np.float64)
        self.cusum_g = 0.0
        self.step_count = 0
        self.reconfig_active = False
        self.detected_time: float | None = None
        self.detected_channel: int | None = None

        # Stage 2 filtered regressor state & RLS covariance (initialized on switch)
        self.y_f = np.zeros(self.n, dtype=np.float64)
        self.f_f = np.zeros(self.n, dtype=np.float64)
        self.Phi_f = np.zeros((self.n, self.p_dim), dtype=np.float64)
        self.theta = np.zeros(self.p_dim, dtype=np.float64)
        self.theta[: self.m] = 1.0  # alpha = 1, w = 0
        self.P_rls = np.diag(np.concatenate([np.full(self.m, 0.35), np.full(self.n, 1.5)]))
        self.alpha_hat = np.ones(self.m, dtype=np.float64)
        self.w_hat = np.zeros(self.n, dtype=np.float64)

    def step(self, t: float, dt: float, y: np.ndarray, x_ref: np.ndarray,
             v_base: np.ndarray, u_base: np.ndarray) -> tuple[np.ndarray, dict]:
        self.step_count += 1
        yn = (y - self.w["xm"]) / self.w["xs"]
        z = _eval_tanh_mlp(yn, self.w["enc"])

        # --- Stage 1: SSM + CUSUM change-point monitor ---
        ssm_err = 0.0
        if self.initialized:
            un = (self.u_prev - self.w["um"]) / self.w["us"]
            z_pred = _eval_tanh_mlp(np.concatenate([self.z_prev, un]), self.w["dyn"])
            ssm_err = float(np.linalg.norm(z - z_pred))
            if self.step_count > 60:
                self.cusum_g = max(0.0, self.cusum_g + (ssm_err - self.cusum_k))
                if (not self.reconfig_active) and (self.cusum_g > self.cusum_h):
                    self.reconfig_active = True
                    self.detected_time = float(t)
                    # Reset Stage-2 RLS filter at switch time (classic cold-start switching)
                    self.y_f = y.copy()
                    self.f_f = np.zeros(self.n, dtype=np.float64)
                    self.Phi_f = np.zeros((self.n, self.p_dim), dtype=np.float64)
        else:
            self.y_f = y.copy()
            self.initialized = True

        # --- Stage 2: Triggered RLS Parameter Identification & Switching Reconfiguration ---
        if self.reconfig_active and self.y_prev is not None:
            # First-order Modulating-Function / State-Variable Filter (eliminates raw dy/dt noise)
            # d/dt(y_f) = a*(y - y_f) = f_f + Phi_f @ theta
            a_f = self.filt_a
            f_prev = self.f_nom_fn(self.y_prev)
            Phi_u = self.B_nom * self.u_prev.reshape(1, -1)
            Phi_now = np.hstack([Phi_u, np.eye(self.n)])

            dy_f = a_f * (self.y_prev - self.y_f)
            self.y_f = self.y_f + dt * dy_f
            self.f_f = self.f_f + dt * a_f * (f_prev - self.f_f)
            self.Phi_f = self.Phi_f + dt * a_f * (Phi_now - self.Phi_f)

            # Target filtered residual: dy_f - f_f ~= Phi_f @ [alpha; w]
            y_reg = dy_f - self.f_f
            # Vector RLS update with forgetting factor lambda
            R_meas = 0.08 * np.eye(self.n)
            S = self.lam * R_meas + self.Phi_f @ self.P_rls @ self.Phi_f.T
            K = (self.P_rls @ self.Phi_f.T) @ np.linalg.inv(S)
            innov = y_reg - self.Phi_f @ self.theta
            self.theta = self.theta + K @ innov
            self.theta[: self.m] = np.clip(self.theta[: self.m], 0.05, 1.10)
            self.theta[self.m :] = np.clip(self.theta[self.m :], -4.0, 4.0)
            self.P_rls = (self.P_rls - K @ self.Phi_f @ self.P_rls) / self.lam
            self.P_rls = 0.5 * (self.P_rls + self.P_rls.T)
            # Covariance windup guard
            tr_cap = 25.0
            tr = float(np.trace(self.P_rls))
            if tr > tr_cap:
                self.P_rls *= tr_cap / tr

            self.alpha_hat = np.minimum(self.theta[: self.m], 1.0)
            self.w_hat = self.theta[self.m :].copy()

            # Once switched on and isolation emerges, record isolated channel
            if self.detected_channel is None and float(np.min(self.alpha_hat)) < 0.88:
                self.detected_channel = int(np.argmin(self.alpha_hat))

            B_eff = self.B_nom * self.alpha_hat.reshape(1, -1)
            u_cmd = exact_rpi_allocate(B_eff, self.B_nom @ u_base, self.u_max, reg=1e-4)
        else:
            u_cmd = u_base.copy()

        self.z_prev = z
        self.y_prev = y.copy()
        self.u_prev = u_cmd.copy()

        return u_cmd, {
            "t": float(t),
            "alpha_hat": self.alpha_hat.copy(),
            "ssm_err": ssm_err,
            "cusum_g": float(self.cusum_g),
            "reconfig_active": bool(self.reconfig_active),
        }


# =============================================================================
# 4. Robust Non-Isolating Control SOTA: Disturbance Observer + Smooth SMC
# =============================================================================

class DOBSmcController:
    """Nonlinear Disturbance Observer (DOB) + Boundary-Layer Sliding Mode Compensator.

    Strong model-free / robust-control SOTA that does NOT isolate actuator faults:
    it treats total actuator deficiency + external load as a lumped matched disturbance
    and adds an aggressive robust correction to v_base, allocating through the nominal B+.
    """

    def __init__(
        self,
        plant_type: str,
        plant_cfg: HopfPlantConfig | AMBPlantConfig,
    ):
        assert plant_type in ("hopf", "amb")
        self.plant_type = plant_type
        self.plant_cfg = plant_cfg
        self.B = build_effectiveness_matrix(plant_cfg.angles_deg)
        self.u_max = float(plant_cfg.u_max)
        if plant_type == "hopf":
            self.B_nom = self.B.copy()
            self.B_pinv = np.linalg.pinv(self.B_nom)
            self.dob_gain = 10.0
            self.smc_gain = 1.6
            self.smc_phi = 0.06
            self.k_lin = 3.0
        else:
            self.B_nom = 2.0 * float(plant_cfg.kappa) * self.B
            self.B_pinv = np.linalg.pinv(self.B_nom)
            self.dob_gain = 14.0
            self.smc_gain = 2.8
            self.smc_phi = 0.08
            self.lambda_s = 3.5  # sliding surface s = e_v + lambda_s * e_q
            self.k_lin = 4.0

        self.detected_time: float | None = None
        self.detected_channel: int | None = None
        self.reset()

    def reset(self) -> None:
        self.d_hat = np.zeros(2, dtype=np.float64)
        self.z_dob = np.zeros(2, dtype=np.float64)
        self.v_prev = np.zeros(2, dtype=np.float64)
        self.initialized = False

    def step(self, t: float, dt: float, y: np.ndarray, x_ref: np.ndarray,
             v_base: np.ndarray, u_base: np.ndarray) -> tuple[np.ndarray, dict]:
        if self.plant_type == "hopf":
            e = y - x_ref
            s = e
            if not self.initialized:
                self.z_dob = -self.dob_gain * y
                self.initialized = True
            else:
                # Nonlinear DOB on state y: d_hat = z_dob + L * y
                f_y = hopf_drift(y, float(self.plant_cfg.mu), float(self.plant_cfg.omega))
                self.d_hat = np.clip(self.z_dob + self.dob_gain * y, -3.5, 3.5)
                dz = -self.dob_gain * (f_y + self.v_prev + self.d_hat)
                self.z_dob = self.z_dob + dt * dz
            dv_smc = -self.d_hat - self.smc_gain * np.tanh(s / self.smc_phi) - self.k_lin * s
        else:
            q, v = y[:2], y[2:4]
            q_r, v_r = x_ref[:2], x_ref[2:4]
            s = (v - v_r) + self.lambda_s * (q - q_r)
            if not self.initialized:
                self.z_dob = -self.dob_gain * v
                self.initialized = True
            else:
                # DOB on rotor velocity dynamics using nominal linearized model
                f_nom = 3.0 * float(self.plant_cfg.kappa) * q - float(self.plant_cfg.c_damp) * v + np.asarray(self.plant_cfg.gravity_load)
                self.d_hat = np.clip(self.z_dob + self.dob_gain * v, -5.0, 5.0)
                dz = -self.dob_gain * (f_nom + self.v_prev + self.d_hat)
                self.z_dob = self.z_dob + dt * dz
            dv_smc = -self.d_hat - self.smc_gain * np.tanh(s / self.smc_phi) - self.k_lin * s

        v_tot = v_base + dv_smc
        u_cmd = np.clip(self.B_pinv @ v_tot, -self.u_max, self.u_max)
        self.v_prev = self.B_nom @ u_cmd
        return u_cmd, {"t": float(t), "d_hat": self.d_hat.copy()}


# =============================================================================
# Standardized Comprehensive Benchmark Audit Metrics
# =============================================================================

def compute_audit_metrics(
    tel: dict,
    plant_type: str,
    fault_time: float | None,
    post_start: float,
    u_max: float,
    controller=None,
    degraded_channel: int | None = 0,
    recovery_tol: float = 0.05,
) -> dict:
    """Compute full SOTA benchmark metrics covering detection, compensation,
    effort, energy spent, chattering (TV), saturation, and crash safety.
    """
    t = tel["t"]
    dt = float(t[1] - t[0])
    u_cmd = tel["u_cmd"]
    if plant_type == "hopf":
        err_vec = tel["x"] - tel["x_ref"]
    else:
        err_vec = tel["x"][:, :2] - tel["x_ref"][:, :2]
    err_norm = np.linalg.norm(err_vec, axis=1)

    t_f = float(fault_time) if fault_time is not None else float(t[-1] + 1.0)
    post = t >= post_start
    after_fault = t >= t_f if fault_time is not None else (t >= 2.0)
    pre_fault = (t >= 2.0) & (t < t_f)

    # 1. Tracking & Compensation accuracy
    rms_post = float(np.sqrt(np.mean(err_norm[post] ** 2)))
    peak_post = float(np.max(err_norm[after_fault])) if np.any(after_fault) else float(np.max(err_norm))

    # Recovery time after post_start (time until error stays < recovery_tol for >= 1.0 s)
    rec_time: float | None = None
    if fault_time is not None:
        win = max(1, int(round(1.0 / dt)))
        idx_start = int(np.searchsorted(t, t_f))
        for k in range(idx_start, len(t) - win):
            if np.all(err_norm[k : k + win] < recovery_tol):
                rec_time = float(t[k] - t_f)
                break

    # 2. Control Energy, Peak Power, Total Variation (Chattering), Saturation
    u_sq = np.sum(u_cmd ** 2, axis=1)
    energy_post = float(np.sum(u_sq[after_fault]) * dt)
    energy_pre = float(np.sum(u_sq[pre_fault]) * dt) if np.any(pre_fault) else 0.0
    mean_power_post = float(np.mean(u_sq[post]))
    peak_power_post = float(np.max(u_sq[after_fault])) if np.any(after_fault) else float(np.max(u_sq))

    du = np.diff(u_cmd, axis=0)
    du_norm = np.linalg.norm(du, axis=1)
    after_fault_du = after_fault[1:]
    tv_post = float(np.sum(du_norm[after_fault_du]))
    tv_rate_post = float(tv_post / max(float(t[-1] - (t_f if fault_time is not None else 2.0)), 1e-6))
    sat_frac_post = float(np.mean(np.max(np.abs(u_cmd[post]), axis=1) >= 0.98 * u_max))

    # 3. Detection, Isolation, False Alarm, Alpha MAE
    det_time = getattr(controller, "detected_time", None) if controller is not None else None
    det_ch = getattr(controller, "detected_channel", None) if controller is not None else None
    if fault_time is not None:
        false_alarm = bool((det_time is not None) and (det_time < fault_time))
        det_latency = float(det_time - fault_time) if (det_time is not None and det_time >= fault_time) else None
        # Fallback channel from final alpha_hat if Stitched CUSUM detected before RLS converged
        if det_time is not None and det_ch is None and tel["diag_records"] and "alpha_hat" in tel["diag_records"][-1]:
            det_ch = int(np.argmin(tel["diag_records"][-1]["alpha_hat"]))
        isolated = bool(det_ch == degraded_channel) if (det_time is not None and det_time >= fault_time and degraded_channel is not None) else False
    else:
        false_alarm = bool(det_time is not None)
        det_latency = None
        isolated = None

    alpha_mae_post = None
    if tel["diag_records"] and "alpha_hat" in tel["diag_records"][0]:
        a_hats = np.array([d["alpha_hat"] for d in tel["diag_records"]])
        n_rec = min(len(a_hats), len(t))
        post_r = t[:n_rec] >= post_start
        if np.any(post_r):
            alpha_mae_post = float(np.mean(np.abs(a_hats[:n_rec][post_r] - tel["alpha_traj"][:n_rec][post_r])))

    out = {
        "rms_post": rms_post,
        "peak_post": peak_post,
        "recovery_time_s": rec_time,
        "energy_post": energy_post,
        "energy_pre": energy_pre,
        "mean_power_post": mean_power_post,
        "peak_power_post": peak_power_post,
        "tv_post": tv_post,
        "tv_rate_post": tv_rate_post,
        "sat_frac_post": sat_frac_post,
        "false_alarm": false_alarm,
        "det_latency_s": det_latency,
        "isolated": isolated,
        "alpha_mae_post": alpha_mae_post,
    }
    if plant_type == "amb" and "crashed" in tel:
        out["crashed"] = bool(tel["crashed"])
        out["crash_time"] = tel["crash_time"]
        out["max_rotor_r"] = float(np.max(tel["rotor_r"]))
    return out
