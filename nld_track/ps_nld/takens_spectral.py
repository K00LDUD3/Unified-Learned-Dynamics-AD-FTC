"""Takens-Spectral Parallel Space (Class B of Parallel-Space Classification — Partial Observability).

Unifies Takens' Delay-Coordinate Embedding Theorem with our Real-Jordan Spectral Parallel Space:
  When velocity sensors do NOT exist (only partial observations y_obs(t) in R^{d_y}, e.g.,
  2D eddy-current probes q(t) on the 4D AMB!), the delay-coordinate vector:
      s_W(t) = [y_obs(t), y_obs(t - tau), ..., y_obs(t - (W-1)*tau)] in R^{W * d_y}
  or its invertible linear Takens divided-difference basis (Class B v2, zero velocity sensors!):
      s_diff(t) = [y_obs(t), (y_obs(t)-y_obs(t-tau))/tau, ..., (y_obs(t-(W-2)tau)-y_obs(t-(W-1)tau))/tau]
  reconstructs a diffeomorphic copy of the full 4D phase space (Takens 1981), and maps
  directly into the EXACT SAME Real-Jordan Spectral Parallel Space P:
      z = [s_norm ;  phi_theta(s_norm)]
  with explicit block-diagonal spectral eigenmode generator Lambda_theta, optional
  state-dependent B_net(s_W), Isostable Lyapunov energy V_spec(s_W), Zero-Bias Proximal
  Fisher flow, and smooth SD-CLF-RPI pullback!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exprim.anchor import BaseConfig
from .config import SpectralSyncConfig
from .spectral_controller import _eval_mlp_and_jac_np, _exact_rpi, _ams_margin, _solve_3x3_scalars


@dataclass(frozen=True)
class TakensSpectralConfig(BaseConfig):
    name: str = "takens_spectral_parallel_space"
    obs_dim: int = 2
    n_actuators: int = 3
    n_delays: int = 5
    delay_stride: int = 2
    n_complex_pairs: int = 4
    n_real_modes: int = 4
    hidden_dim: int = 64
    n_hidden: int = 2
    # Class B v2 upgrades (backwards-compatible defaults!)
    use_diff_basis: bool = False       # Invertible Takens divided-difference delay basis (still 100% pos-only!)
    state_dependent_g: bool = False    # Regularized B_net(s_W) capturing nonlinear air-gap in delay space!
    dB_reg: float = 8e-3
    pde_weight: float = 0.03
    ortho_weight: float = 0.03
    rollout_horizon: int = 8
    batch_size: int = 2048
    epochs: int = 120
    lr: float = 2.5e-3
    weight_decay: float = 1e-5
    device: str = "cuda"

    @property
    def delay_dim(self) -> int:
        return self.obs_dim * self.n_delays

    @property
    def eigen_dim(self) -> int:
        return 2 * self.n_complex_pairs + self.n_real_modes

    @property
    def parallel_dim(self) -> int:
        return self.delay_dim + self.eigen_dim


def _tanh_mlp(in_dim: int, out_dim: int, hidden: int, n_hidden: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


def build_delay_vector(buf: np.ndarray, n_delays: int, stride: int, dt: float, use_diff_basis: bool) -> np.ndarray:
    """Build single delay vector from rolling buffer of position-only samples (newest at buf[-1])."""
    qs = [buf[-1 - k * stride] for k in range(n_delays)]
    if not use_diff_basis:
        return np.concatenate(qs)
    tau = max(stride * dt, 1e-6)
    parts = [qs[0]]
    for k in range(n_delays - 1):
        parts.append((qs[k] - qs[k + 1]) / tau)
    return np.concatenate(parts)


def build_delay_embeddings(
    trajs_Y_obs: list[np.ndarray],
    trajs_U: list[np.ndarray],
    n_delays: int,
    stride: int,
    dt: float = 0.005,
    use_diff_basis: bool = False,
):
    Xs, Us = [], []
    span = (n_delays - 1) * stride
    tau = max(stride * dt, 1e-6)
    for Y, U in zip(trajs_Y_obs, trajs_U):
        T = len(Y)
        if T <= span + 2:
            continue
        slices = [Y[span - k * stride : T - k * stride] for k in range(n_delays)]
        if use_diff_basis:
            parts = [slices[0]] + [(slices[k] - slices[k + 1]) / tau for k in range(n_delays - 1)]
            D = np.hstack(parts)
        else:
            D = np.hstack(slices)
        Xs.append(D.astype(np.float32))
        Us.append(U[span:].astype(np.float32))
    return Xs, Us


class TakensSpectralParallelSpace(nn.Module):
    """Class B Parallel Space: Takens Delay-Coordinate Embedding -> Real-Jordan Spectral Eigenmodes."""

    def __init__(self, cfg: TakensSpectralConfig):
        super().__init__()
        self.cfg = cfg
        self.obs_dim = cfg.obs_dim
        self.n = cfg.delay_dim
        self.m = cfg.n_actuators
        self.p = cfg.n_complex_pairs
        self.q = cfg.n_real_modes
        self.k_e = cfg.eigen_dim
        self.k = cfg.parallel_dim
        self.state_dependent_g = cfg.state_dependent_g

        self.phi_net = _tanh_mlp(self.n, self.k_e, cfg.hidden_dim, cfg.n_hidden)
        init_sigmas = torch.linspace(0.0, -1.5, self.p) if self.p > 0 else torch.zeros(0)
        target_w = torch.linspace(0.8, 3.0, self.p) if self.p > 0 else torch.zeros(0)
        init_omegas = torch.log(torch.expm1(torch.clamp(target_w - 0.05, min=0.1))) if self.p > 0 else torch.zeros(0)
        self.sigma_raw = nn.Parameter(init_sigmas)
        self.omega_raw = nn.Parameter(init_omegas)
        self.real_decay_raw = nn.Parameter(torch.linspace(0.3, 2.0, self.q))

        self.C_dec = nn.Parameter(torch.randn(self.n, self.k_e) * 0.2)
        self.C_drift = nn.Parameter(torch.randn(self.n, self.k) * 0.05)
        self.B0 = nn.Parameter(torch.randn(self.n, self.m) * 0.15)
        if cfg.state_dependent_g:
            bh = max(24, cfg.hidden_dim // 2)
            # Only depends on current + 1-step delay position (first 2*obs_dim coords) for crisp low-variance B(q)!
            self.b_in_dim = min(self.n, 2 * self.obs_dim)
            self.B_net = _tanh_mlp(self.b_in_dim, self.n * self.m, bh, 1)
            nn.init.zeros_(self.B_net[-1].weight)
            nn.init.zeros_(self.B_net[-1].bias)
        else:
            self.b_in_dim = 0
            self.B_net = None

        self.register_buffer("x_mean", torch.zeros(self.n))
        self.register_buffer("x_std", torch.ones(self.n))

    def set_stats(self, D_all: np.ndarray, device: torch.device) -> None:
        self.x_mean.copy_(torch.tensor(D_all.mean(axis=0), dtype=torch.float32, device=device))
        self.x_std.copy_(torch.tensor(D_all.std(axis=0) + 1e-6, dtype=torch.float32, device=device))

    def get_eigenvalues(self):
        sigmas = 4.5 * torch.tanh(self.sigma_raw / 4.5)
        omegas = F.softplus(self.omega_raw) + 0.05
        real_lambdas = -(F.softplus(self.real_decay_raw) + 0.05)
        return sigmas, omegas, real_lambdas

    def build_lambda_matrix(self) -> torch.Tensor:
        dev, dtp = self.C_drift.device, self.C_drift.dtype
        Lam = torch.zeros((self.k_e, self.k_e), device=dev, dtype=dtp)
        sigmas, omegas, real_lambdas = self.get_eigenvalues()
        for j in range(self.p):
            i = 2 * j
            Lam[i, i] = sigmas[j]; Lam[i, i + 1] = -omegas[j]
            Lam[i + 1, i] = omegas[j]; Lam[i + 1, i + 1] = sigmas[j]
        for r in range(self.q):
            Lam[2 * self.p + r, 2 * self.p + r] = real_lambdas[r]
        return Lam

    def build_full_generator(self) -> torch.Tensor:
        Lam = self.build_lambda_matrix()
        K = torch.zeros((self.k, self.k), device=Lam.device, dtype=Lam.dtype)
        K[: self.n, :] = self.C_drift
        K[self.n :, self.n :] = Lam
        return K

    def lift(self, s_delay: torch.Tensor) -> torch.Tensor:
        sn = (s_delay - self.x_mean) / self.x_std
        return torch.cat([sn, self.phi_net(sn)], dim=-1)

    def B_norm(self, sn: torch.Tensor) -> torch.Tensor:
        B_base = self.B0.unsqueeze(0).expand(sn.shape[0], -1, -1)
        if self.state_dependent_g and self.B_net is not None:
            dB = self.B_net(sn[:, : self.b_in_dim]).view(sn.shape[0], self.n, self.m)
            return B_base + dB
        return B_base

    def lift_jacobian_norm(self, sn: torch.Tensor) -> torch.Tensor:
        B_sz = sn.shape[0]
        I_n = torch.eye(self.n, device=sn.device, dtype=sn.dtype).unsqueeze(0).expand(B_sz, -1, -1)
        h = sn
        J_phi = I_n
        for layer in self.phi_net:
            if isinstance(layer, nn.Linear):
                h = layer(h)
                J_phi = torch.matmul(layer.weight.unsqueeze(0), J_phi)
            elif isinstance(layer, nn.Tanh):
                th = torch.tanh(h)
                J_phi = (1.0 - th * th).unsqueeze(-1) * J_phi
                h = th
        return torch.cat([I_n, J_phi], dim=1)

    def dz_dt(self, z: torch.Tensor, u: torch.Tensor, K_mat: torch.Tensor) -> torch.Tensor:
        sn = z[:, : self.n]
        J = self.lift_jacobian_norm(sn)
        B_mat = self.B_norm(sn)
        ctrl_n = torch.bmm(B_mat, u.unsqueeze(-1)).squeeze(-1)
        ctrl = torch.bmm(J, ctrl_n.unsqueeze(-1)).squeeze(-1)
        return z @ K_mat.T + ctrl

    def rk4_step(self, z: torch.Tensor, u: torch.Tensor, dt: float, K_mat: torch.Tensor) -> torch.Tensor:
        k1 = self.dz_dt(z, u, K_mat)
        k2 = self.dz_dt(z + 0.5 * dt * k1, u, K_mat)
        k3 = self.dz_dt(z + 0.5 * dt * k2, u, K_mat)
        k4 = self.dz_dt(z + dt * k3, u, K_mat)
        return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extract_numpy_weights(self) -> dict:
        def _seq(seq):
            return [(l.weight.detach().cpu().numpy().astype(np.float64),
                     l.bias.detach().cpu().numpy().astype(np.float64))
                    for l in seq if isinstance(l, nn.Linear)]
        with torch.no_grad():
            sg, om, rl = self.get_eigenvalues()
            Lam = self.build_lambda_matrix().cpu().numpy().astype(np.float64)
            K = self.build_full_generator().cpu().numpy().astype(np.float64)
        w_l = np.zeros(self.k_e, dtype=np.float64)
        sg_np = sg.cpu().numpy(); rl_np = rl.cpu().numpy()
        for j in range(self.p):
            if sg_np[j] < -0.05:
                w_l[2 * j] = w_l[2 * j + 1] = min(abs(sg_np[j]), 3.0)
        for r in range(self.q):
            w_l[2 * self.p + r] = min(abs(rl_np[r]), 3.0)
        w_l /= max(float(np.sum(w_l)), 1e-6)
        return {
            "obs_dim": self.obs_dim, "n_delays": self.cfg.n_delays, "delay_stride": self.cfg.delay_stride,
            "use_diff_basis": bool(self.cfg.use_diff_basis),
            "state_dependent_g": bool(self.state_dependent_g), "b_in_dim": int(self.b_in_dim),
            "n": self.n, "m": self.m, "p": self.p, "q": self.q, "k_e": self.k_e, "k": self.k,
            "x_mean": self.x_mean.detach().cpu().numpy().astype(np.float64),
            "x_std": self.x_std.detach().cpu().numpy().astype(np.float64),
            "sigmas": sg_np.astype(np.float64), "omegas": om.cpu().numpy().astype(np.float64),
            "real_lambdas": rl_np.astype(np.float64), "Lambda": Lam, "K": K,
            "C_drift": self.C_drift.detach().cpu().numpy().astype(np.float64),
            "B0": self.B0.detach().cpu().numpy().astype(np.float64),
            "phi_layers": _seq(self.phi_net),
            "B_layers": _seq(self.B_net) if (self.state_dependent_g and self.B_net is not None) else [],
            "lyap_weights": w_l,
        }


def train_takens_spectral(
    model: TakensSpectralParallelSpace,
    trajs_Y_obs: list[np.ndarray],
    trajs_U: list[np.ndarray],
    dt: float,
    cfg: TakensSpectralConfig,
    device: torch.device,
    logger=None,
    stride: int = 8,
) -> dict:
    D_trajs, U_trajs = build_delay_embeddings(
        trajs_Y_obs, trajs_U, cfg.n_delays, cfg.delay_stride, dt=dt, use_diff_basis=cfg.use_diff_basis
    )
    model.set_stats(np.vstack(D_trajs), device)
    X_w, U_w = [], []
    H = cfg.rollout_horizon
    for D, U in zip(D_trajs, U_trajs):
        for i in range(0, len(D) - H - 1, stride):
            X_w.append(D[i : i + H + 1]); U_w.append(U[i : i + H])
    X_gpu = torch.from_numpy(np.asarray(X_w, dtype=np.float32)).to(device)
    U_gpu = torch.from_numpy(np.asarray(U_w, dtype=np.float32)).to(device)
    n_tot = X_gpu.shape[0]
    bs = min(max(cfg.batch_size, 256), 512)

    no_decay = {"B0", "sigma_raw", "omega_raw", "real_decay_raw"}
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if n in no_decay], "weight_decay": 0.0, "lr": cfg.lr * 2.5},
        {"params": [p for n, p in model.named_parameters() if n not in no_decay], "weight_decay": cfg.weight_decay},
    ], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.04)
    model.train()
    hist = {"loss": [], "phys": []}
    for epoch in range(cfg.epochs):
        perm = torch.randperm(n_tot, device=device)
        tl = tp = 0.0
        for s in range(0, n_tot, bs):
            idx = perm[s : s + bs]
            bx, bu = X_gpu[idx], U_gpu[idx]
            bsz = bx.shape[0]
            opt.zero_grad(set_to_none=True)
            K_mat = model.build_full_generator()
            Lam = K_mat[model.n :, model.n :]
            z0 = model.lift(bx[:, 0]); z = z0
            lp = ls = torch.tensor(0.0, device=device)
            for h in range(H):
                z = model.rk4_step(z, bu[:, h], dt, K_mat)
                zt = model.lift(bx[:, h + 1])
                lp = lp + torch.mean((z[:, : model.n] - zt[:, : model.n]) ** 2)
                pe2 = torch.mean((z[:, model.n :] - zt[:, model.n :]) ** 2, dim=0)
                ls = ls + torch.mean(pe2 / (torch.var(zt[:, model.n :], dim=0) + 1e-2))
            lp = lp / H; ls = ls / H

            sn0 = z0[:, : model.n]; phi0 = z0[:, model.n :]
            J_phi0 = model.lift_jacobian_norm(sn0)[:, model.n :, :]
            f0 = z0 @ model.C_drift.T
            lhs = torch.bmm(J_phi0, f0.unsqueeze(-1)).squeeze(-1)
            rhs = phi0 @ Lam.T
            l_pde = torch.mean(torch.mean((lhs - rhs) ** 2, dim=0) / (torch.var(phi0, dim=0) + 1e-2))
            l_rec = torch.mean((phi0 @ model.C_dec.T - sn0) ** 2)
            pc = phi0 - phi0.mean(dim=0, keepdim=True)
            cov = (pc.T @ pc) / max(bsz - 1, 1)
            dv = torch.diagonal(cov)
            l_ort = torch.mean((dv - 1.0) ** 2) + 0.5 * torch.mean((cov - torch.diag(dv)) ** 2)
            l_dB = torch.tensor(0.0, device=device)
            if model.state_dependent_g and model.B_net is not None:
                dB0 = model.B_net(sn0[:, : model.b_in_dim])
                l_dB = torch.mean(dB0 ** 2)

            loss = (
                100.0 * lp + 1.0 * ls + cfg.pde_weight * l_pde + 0.15 * l_rec
                + cfg.ortho_weight * l_ort + 1e-3 * torch.mean(model.C_drift ** 2)
                + (10.0 * cfg.dB_reg) * l_dB
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tl += loss.item() * bsz; tp += lp.item() * bsz
        sched.step()
        hist["loss"].append(tl / n_tot); hist["phys"].append(tp / n_tot)
        if logger and (epoch % 30 == 0 or epoch == cfg.epochs - 1):
            logger.info(f"Takens-PS Epoch {epoch:03d}/{cfg.epochs} | loss={tl/n_tot:.5f} | phys={tp/n_tot:.5f}")
    model.eval()
    return hist


class TakensSpectralController:
    """Position-Only (Zero Velocity Sensors!) Singular Spectral Parallel-Space Controller (Class B v1 & v2)."""

    def __init__(self, model: TakensSpectralParallelSpace, cfg: SpectralSyncConfig, u_max: float = 0.90,
                 alpha_healthy_cal: np.ndarray | None = None):
        self.cfg = cfg
        self.u_max = float(u_max)
        w = model.extract_numpy_weights()
        self.obs_dim: int = w["obs_dim"]
        self.n_delays: int = w["n_delays"]
        self.delay_stride: int = w["delay_stride"]
        self.use_diff_basis: bool = w["use_diff_basis"]
        self.state_dep: bool = w["state_dependent_g"]
        self.b_in_dim: int = w["b_in_dim"]
        self.n: int = w["n"]
        self.m: int = w["m"]
        self.p: int = w["p"]
        self.q: int = w["q"]
        self.k_e: int = w["k_e"]
        self.k: int = w["k"]
        self.x_mean: np.ndarray = np.ascontiguousarray(w["x_mean"], dtype=np.float64)
        self.x_std: np.ndarray = np.ascontiguousarray(w["x_std"], dtype=np.float64)
        self.inv_x_std: np.ndarray = np.ascontiguousarray(1.0 / self.x_std, dtype=np.float64)
        self.Lambda: np.ndarray = np.ascontiguousarray(w["Lambda"], dtype=np.float64)
        self.sigmas: np.ndarray = np.ascontiguousarray(w["sigmas"], dtype=np.float64)
        self.omegas: np.ndarray = np.ascontiguousarray(w["omegas"], dtype=np.float64)
        self.real_lambdas: np.ndarray = np.ascontiguousarray(w["real_lambdas"], dtype=np.float64)
        self.C_drift: np.ndarray = np.ascontiguousarray(w["C_drift"], dtype=np.float64)
        self.B0_raw: np.ndarray = np.ascontiguousarray(w["B0"], dtype=np.float64)
        self.phi_layers = [(np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)) for W, b in w["phi_layers"]]
        self.B_layers = [(np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)) for W, b in w["B_layers"]]
        self.lyap_w: np.ndarray = np.ascontiguousarray(w["lyap_weights"], dtype=np.float64)
        self.alpha_cal = np.ones(self.m, dtype=np.float64) if alpha_healthy_cal is None else np.asarray(alpha_healthy_cal, dtype=np.float64)

        # Fast 3-layer phi MLP + 2-layer B_net caches
        self._fast_phi = (len(self.phi_layers) == 3)
        if self._fast_phi:
            self._W0, self._b0 = self.phi_layers[0]
            self._W1, self._b1 = self.phi_layers[1]
            self._W2, self._b2 = self.phi_layers[2]
        self._fast_B = (self.state_dep and len(self.B_layers) == 2)
        if self._fast_B:
            self._BW0, self._Bb0 = self.B_layers[0]
            self._BW1, self._Bb1 = self.B_layers[1]

        # Apply healthy baseline calibration cleanly to B0 (and dynamically to B(s_W)!)
        self.B0 = self.B0_raw * self.alpha_cal.reshape(1, -1)
        eig_max = float(np.max(np.real(np.linalg.eigvals(w["K"]))))
        self.L = max(cfg.observer_gain_L, eig_max + 2.5)

        # Project B onto its dominant rank-2 physical actuation subspace U_act
        if self.use_diff_basis:
            # In Takens divided-difference basis, rows [obs_dim : 2*obs_dim] carry the exact
            # leading finite-difference velocity channel (q(t)-q(t-tau))/tau!
            # We still discover U_act purely from SVD of B0 (equation-free!)
            U_b, s_b, _ = np.linalg.svd(self.B0, full_matrices=False)
        else:
            U_b, s_b, _ = np.linalg.svd(self.B0, full_matrices=False)
        self.act_rank = max(1, min(self.obs_dim, int(np.sum(s_b > 0.25 * s_b[0]))))
        self.U_act = np.ascontiguousarray(U_b[:, : self.act_rank])        # (n, act_rank)
        self.U_act_T = np.ascontiguousarray(self.U_act.T)
        self.B_act0 = self.U_act_T @ self.B0                              # (act_rank, m)
        self._I_m = np.eye(self.m, dtype=np.float64)
        self._ones_m = np.ones(self.m, dtype=np.float64)
        self._lam_phi = np.zeros(self.k_e, dtype=np.float64)
        self._p2 = 2 * self.p
        self.buf_len = (self.n_delays - 1) * self.delay_stride + 1
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.buf = np.zeros((self.buf_len, self.obs_dim), dtype=np.float64)
        self.ref_buf = np.zeros((self.buf_len, self.obs_dim), dtype=np.float64)
        self.z_hat = np.zeros(self.k, dtype=np.float64)
        self.d_hat = np.zeros(self.n, dtype=np.float64)
        self.d_ctrl = np.zeros(self.act_rank, dtype=np.float64)
        self.Phi_f = np.zeros((self.act_rank, self.m), dtype=np.float64)
        self.q_f = np.zeros(self.act_rank, dtype=np.float64)
        self.Phi_dc = np.zeros((self.act_rank, self.m), dtype=np.float64)
        self.y_dc = np.zeros(self.act_rank, dtype=np.float64)
        self.M_sig = np.zeros((self.m, self.m), dtype=np.float64)
        self.r_sig = np.zeros(self.m, dtype=np.float64)
        self.alpha_raw = np.ones(self.m, dtype=np.float64)
        self.alpha_hat = np.ones(self.m, dtype=np.float64)
        self._cnt = np.zeros(self.m, dtype=int)
        self.detected_time: float | None = None
        self.detected_channel: int | None = None

    def _eval_B(self, sn_hat: np.ndarray) -> np.ndarray:
        if self._fast_B:
            dB = (self._BW1 @ np.tanh(self._BW0 @ sn_hat[: self.b_in_dim] + self._Bb0) + self._Bb1).reshape(self.n, self.m)
            return (self.B0_raw + dB) * self.alpha_cal.reshape(1, -1)
        elif self.state_dep and self.B_layers:
            dB_f, _ = _eval_mlp_and_jac_np(sn_hat[: self.b_in_dim], self.B_layers, need_jac=False)
            return (self.B0_raw + dB_f.reshape(self.n, self.m)) * self.alpha_cal.reshape(1, -1)
        return self.B0

    def step(self, t: float, dt: float, y_meas: np.ndarray, x_ref: np.ndarray,
             v_base: np.ndarray, u_base: np.ndarray) -> tuple[np.ndarray, dict]:
        # Strictly reads ONLY position y_meas[:obs_dim] — ZERO velocity info!
        q_obs = y_meas[: self.obs_dim]
        q_ref = x_ref[: self.obs_dim]
        if not self.initialized:
            self.buf[:] = q_obs
            self.ref_buf[:] = q_ref
            s_cur = build_delay_vector(self.buf, self.n_delays, self.delay_stride, dt, self.use_diff_basis)
            sn = (s_cur - self.x_mean) * self.inv_x_std
            if self._fast_phi:
                phi_v = self._W2 @ np.tanh(self._W1 @ np.tanh(self._W0 @ sn + self._b0) + self._b1) + self._b2
            else:
                phi_v, _ = _eval_mlp_and_jac_np(sn, self.phi_layers, need_jac=False)
            self.z_hat[: self.n] = sn
            self.z_hat[self.n :] = phi_v
            self.initialized = True
        else:
            self.buf[:-1] = self.buf[1:]
            self.buf[-1] = q_obs
            self.ref_buf[:-1] = self.ref_buf[1:]
            self.ref_buf[-1] = q_ref
            s_cur = build_delay_vector(self.buf, self.n_delays, self.delay_stride, dt, self.use_diff_basis)

        sn_obs = (s_cur - self.x_mean) * self.inv_x_std
        sn_hat = self.z_hat[: self.n]

        if self._fast_phi:
            phi_obs = self._W2 @ np.tanh(self._W1 @ np.tanh(self._W0 @ sn_obs + self._b0) + self._b1) + self._b2
            h1_hat = np.tanh(self._W0 @ sn_hat + self._b0)
            h2_hat = np.tanh(self._W1 @ h1_hat + self._b1)
            d1_hat = 1.0 - h1_hat * h1_hat
            d2_hat = 1.0 - h2_hat * h2_hat
            J_phi_hat = None
        else:
            phi_obs, _ = _eval_mlp_and_jac_np(sn_obs, self.phi_layers, need_jac=False)
            _, J_phi_hat = _eval_mlp_and_jac_np(sn_hat, self.phi_layers, need_jac=True)

        B_cur = self._eval_B(sn_hat)
        B_act = self.U_act_T @ B_cur  # (act_rank, m)

        # Smooth SD-CLF-RPI pullback directly inside the discovered 2D Takens actuation plane!
        min_a = float(np.min(self.alpha_hat))
        w_start = 1.0 - math.exp(-t / 0.35) if t > 0.0 else 0.0
        s_fault = max(0.0, min(1.0, (self.cfg.transp_thr - min_a) / 0.04))
        sd_active = self.cfg.use_defect_pullback and (self.cfg.defect_always_on or s_fault > 0.0)
        sc_active = (self.cfg.sync_contraction_gain > 0.0) and (self.cfg.defect_always_on or s_fault > 0.0)

        if (s_fault <= 0.0) and (not sd_active) and (not sc_active):
            u_cmd = u_base.copy()
        else:
            v_nom = B_act @ u_base
            mu_hat = _ams_margin(v_nom, B_act, self.alpha_hat, self.u_max)
            ams_taper = max(0.15, min(1.0, 1.15 - 0.85 * mu_hat))
            v_tgt = v_nom.copy()
            if sd_active:
                sd_blend = w_start if self.cfg.defect_always_on else (w_start * s_fault)
                dv_sd = (-self.cfg.defect_gain * sd_blend) * self.d_ctrl
                sd_n = math.sqrt(float(np.dot(dv_sd, dv_sd)))
                if sd_n > self.cfg.defect_max_force:
                    dv_sd *= self.cfg.defect_max_force / sd_n
                v_tgt = v_tgt + dv_sd
            if sc_active:
                s_ref = build_delay_vector(self.ref_buf, self.n_delays, self.delay_stride, dt, self.use_diff_basis)
                sn_ref = (s_ref - self.x_mean) * self.inv_x_std
                # Denoised delay-space error projected cleanly into actuation plane + position channel!
                ds_err = sn_hat - sn_ref
                s_sync = self.U_act_T @ ds_err
                if self.use_diff_basis:
                    # Also couple normalized position error (rows 0:obs_dim) via leading U_act orientation
                    q_proj = self.U_act_T[:, self.obs_dim : 2 * self.obs_dim] @ ds_err[: self.obs_dim]
                    s_sync = s_sync + self.cfg.sync_lambda_c * q_proj
                sc_blend = (w_start if self.cfg.defect_always_on else (w_start * s_fault)) * ams_taper
                dv_sc = (-self.cfg.sync_contraction_gain * sc_blend) * s_sync
                sc_n = math.sqrt(float(np.dot(dv_sc, dv_sc)))
                if sc_n > self.cfg.sync_max_force:
                    dv_sc *= self.cfg.sync_max_force / sc_n
                v_tgt = v_tgt + dv_sc

            if self.cfg.use_ams_homotopy:
                mu_t = _ams_margin(v_tgt, B_act, self.alpha_hat, self.u_max)
                if mu_t > self.cfg.ams_homotopy_margin:
                    v_tgt = v_tgt * (self.cfg.ams_homotopy_margin / mu_t)
            B_eff = B_act * self.alpha_hat.reshape(1, -1)
            u_rpi = _exact_rpi(B_eff, v_tgt, self.u_max, reg=self.cfg.pullback_reg)
            u_cmd = u_rpi if (self.cfg.defect_always_on and (sd_active or sc_active)) else ((1.0 - s_fault) * u_base + s_fault * u_rpi)

        # Decoupled O(k_e) Takens-Spectral observer + Zero-Bias Proximal Fisher in U_act subspace!
        e_s = sn_obs - sn_hat
        phi_hat = self.z_hat[self.n :]
        e_phi = phi_obs - phi_hat
        self.d_hat = np.clip(self.d_hat + dt * (self.cfg.omega_d * self.L * e_s), -8.0, 8.0)
        d_act = self.U_act_T @ self.d_hat
        a_ctrl = min(1.0, dt * self.cfg.defect_ctrl_omega)
        self.d_ctrl += a_ctrl * (d_act - self.d_ctrl)

        au = self.alpha_raw * u_cmd
        ctrl_n = B_cur @ au + self.d_hat
        self.z_hat[: self.n] += dt * (self.C_drift @ self.z_hat + ctrl_n + self.L * e_s)

        if self.p > 0:
            p2 = self._p2
            pr = phi_hat[0:p2:2]; pi = phi_hat[1:p2:2]
            self._lam_phi[0:p2:2] = self.sigmas * pr - self.omegas * pi
            self._lam_phi[1:p2:2] = self.omegas * pr + self.sigmas * pi
        if self.q > 0:
            self._lam_phi[self._p2 :] = self.real_lambdas * phi_hat[self._p2 :]

        if self._fast_phi:
            jvp_ctrl = self._W2 @ (d2_hat * (self._W1 @ (d1_hat * (self._W0 @ ctrl_n))))
        else:
            jvp_ctrl = J_phi_hat @ ctrl_n
        self.z_hat[self.n :] += dt * (self._lam_phi + jvp_ctrl + self.L * e_phi)

        # Zero-Bias Proximal Total-Defect Fisher Flow in U_act subspace
        Phi_now = B_act * u_cmd.reshape(1, -1)
        q_now = B_act @ au
        a_lp = min(1.0, dt * self.cfg.omega_d)
        self.Phi_f += a_lp * (Phi_now - self.Phi_f)
        self.q_f += a_lp * (q_now - self.q_f)
        y_f = d_act + self.q_f

        a_dc = min(1.0, dt * self.cfg.omega_dc)
        self.Phi_dc += a_dc * (self.Phi_f - self.Phi_dc)
        self.y_dc += a_dc * (y_f - self.y_dc)
        Phi_ac = self.Phi_f - self.Phi_dc
        y_ac = y_f - self.y_dc

        r_inst = y_ac - Phi_ac @ self.alpha_raw
        c_d = max(self.cfg.cauchy_delta, 1e-3)
        w_eff = (1.0 - math.exp(-t / 0.8)) / (1.0 + float(np.dot(r_inst, r_inst)) / (c_d * c_d))
        self.M_sig += dt * (-self.cfg.beta_f * self.M_sig + w_eff * (Phi_ac.T @ Phi_ac))
        self.r_sig += dt * (-self.cfg.beta_f * self.r_sig + w_eff * (Phi_ac.T @ y_ac))
        grad_res = (self.r_sig - self.M_sig @ self.alpha_raw) + self.cfg.prior_anchor * (self._ones_m - self.alpha_raw)
        if self.m == 3:
            da0, da1, da2 = _solve_3x3_scalars(self.M_sig + self.cfg.lam_a * self._I_m, grad_res)
            d_a = np.array([da0, da1, da2], dtype=np.float64)
        else:
            d_a = np.linalg.solve(self.M_sig + self.cfg.lam_a * self._I_m, grad_res)
        self.alpha_raw = np.clip(self.alpha_raw + (dt / max(self.cfg.tau_a, dt)) * d_a, self.cfg.alpha_min, 1.12)
        self.alpha_hat = np.minimum(self.alpha_raw, 1.0)

        if t >= self.cfg.warmup_s:
            for ch in range(self.m):
                if self.alpha_hat[ch] < self.cfg.diag_alpha_threshold:
                    self._cnt[ch] += 1
                else:
                    self._cnt[ch] = 0
            if self.detected_time is None and np.any(self._cnt >= self.cfg.diag_persist):
                self.detected_time = float(t)
                self.detected_channel = int(np.argmin(self.alpha_hat))

        return u_cmd, {"t": float(t), "alpha_hat": self.alpha_hat.copy(), "e_phi_norm": math.sqrt(float(np.dot(e_phi, e_phi)))}
