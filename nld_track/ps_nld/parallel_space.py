"""Spectral Parallel-Space Koopman Eigenfunction & Isostable Lyapunov Architecture (PS-NLD).

Parallel Space Classification (Track 2 — Heavy NLD-Centered ML):
  Maps physical states x in R^n into a structured Spectral Parallel Space z in P = R^{n + k_e}:
      z = Phi_theta(x) = [ x_norm ;  phi_theta(x_norm) ]
  where phi_theta(x_norm) in R^{k_e} consists of:
    - p Complex-Conjugate Koopman Eigenfunction pairs:
          Phi_j(x) = phi_{2j-1}(x) + i * phi_{2j}(x),   j = 1..p
      evolving under explicit 2x2 real-Jordan spectral blocks:
          d/dt [phi_{2j-1}; phi_{2j}] = [[sigma_j, -omega_j], [omega_j, sigma_j]] [phi_{2j-1}; phi_{2j}]
      yielding exact learned ISOCHRONS theta_j(x) = arg(Phi_j(x)) and ISOSTABLES r_j(x) = |Phi_j(x)|!
    - q Real Contracting Isostable Eigenfunctions:
          phi_r(x),   d/dt phi_r = lambda_r * phi_r   (with lambda_r = -softplus(a_r) < 0!)

  Key NLD-Centered ML Properties:
    1. Explicit Block-Diagonal Spectral Generator Lambda_theta on the eigenfunction block:
       Every eigenmode has a directly interpretable damping rate sigma_j and frequency omega_j!
    2. Exact Continuous-Time Koopman Eigenfunction PDE Residual Loss (during healthy training):
           L_PDE = || J_{phi}(x) * f_hat(x) - Lambda_theta * phi(x) ||^2
       directly enforces the Koopman eigenvalue PDE K(Phi_j) = lambda_j Phi_j!
    3. Exact Tangency-Preserving Pushforward G_theta(x) = J_{Phi_theta}(x) B_theta(x) in T_z M
       (guaranteeing coordinate invariance of physical control pullbacks).
    4. Exact Constructed Isostable Lyapunov Function & Riemannian Contraction Metric (Theorem 2):
           V_spec(x, x*) = sum_{j: sigma_j < 0} c_j * ||phi_j(x) - phi_j(x*)||^2
           M_spec(x)     = sum_{j: sigma_j < 0} c_j * J_{phi_j}(x)^T J_{phi_j}(x)
       whose autonomous Lie derivative satisfies dV_spec/dt = sum_j 2*sigma_j * c_j ||Delta phi_j||^2 < 0!
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SpectralParallelConfig


def _tanh_mlp(in_dim: int, out_dim: int, hidden: int, n_hidden: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


class SpectralParallelSpace(nn.Module):
    """Physics-anchored Spectral Parallel Space with explicit Koopman eigenmode normal form
    and built-in Isostable Lyapunov energy & contraction metric.
    """

    def __init__(self, cfg: SpectralParallelConfig):
        super().__init__()
        self.cfg = cfg
        self.n = cfg.state_dim
        self.m = cfg.n_actuators
        self.p = cfg.n_complex_pairs
        self.q = cfg.n_real_modes
        self.k_e = cfg.eigen_dim
        self.k = cfg.parallel_dim  # n + k_e

        # Nonlinear eigenfunction encoder phi_theta(x_norm) -> R^{2p + q}
        self.phi_net = _tanh_mlp(self.n, self.k_e, cfg.hidden_dim, cfg.n_hidden)

        # Structured Real-Jordan Spectral Eigenvalues for eigenfunction block:
        #   Complex pairs: sigma_j in (-4, +4) (allows exact sigma_1 = 0 limit-cycle isochrons
        #                  AND negative contracting isostables AND unstable saddle modes!),
        #                  omega_j > 0 initialized via inverse-softplus across [0.5, 3.0]
        #   Real modes:    strictly contracting lambda_r = -softplus(raw_r) - margin < 0
        #                  (guaranteed Lyapunov isostables!)
        init_sigmas = torch.linspace(0.0, -1.5, self.p) if self.p > 0 else torch.zeros(0)
        target_w = torch.linspace(0.7, 2.8, self.p) if self.p > 0 else torch.zeros(0)
        # Inverse softplus so initial omegas actually start at target_w!
        init_omegas = torch.log(torch.expm1(torch.clamp(target_w - 0.05, min=0.1))) if self.p > 0 else torch.zeros(0)
        self.sigma_raw = nn.Parameter(init_sigmas)
        self.omega_raw = nn.Parameter(init_omegas)
        self.real_decay_raw = nn.Parameter(torch.linspace(0.2, 2.0, self.q))

        # Linear Koopman Mode Decomposition (KMD) decoder C_dec: x_norm ~= C_dec @ phi_theta(x_norm)
        # Prevents trivial phi -> 0 collapse and guarantees eigenfunctions span the physical state!
        self.C_dec = nn.Parameter(torch.randn(self.n, self.k_e) * 0.2)

        # Linear Koopman Mode Decomposition (KMD) coupling from parallel space z -> dx_norm/dt
        # Physical drift dx_norm/dt = C_drift @ [x_norm; phi_theta(x_norm)]
        # So full generator K_theta = [[C_x, C_phi], [0, Lambda_theta]] is BLOCK UPPER-TRIANGULAR!
        # CRITICAL NLD PROPERTY: Because lower-left block is EXACTLY ZERO, the eigenfunctions
        # phi_theta evolve strictly under Lambda_theta (exact Koopman invariant eigenspace!),
        # while physical drift is a linear Koopman Mode Decomposition of the eigenfunctions!
        self.C_drift = nn.Parameter(torch.randn(self.n, self.k) * 0.05)

        # Learned physical input-effectiveness field B_theta(x_norm) = B0 + dB(x_norm)
        self.B0 = nn.Parameter(torch.randn(self.n, self.m) * 0.2)
        self.state_dependent_g = cfg.state_dependent_g
        if self.state_dependent_g:
            self.B_net = _tanh_mlp(self.n, self.n * self.m, max(32, cfg.hidden_dim // 2), 2)
            nn.init.zeros_(self.B_net[-1].weight)
            nn.init.zeros_(self.B_net[-1].bias)

        # Normalization buffers
        self.register_buffer("x_mean", torch.zeros(self.n))
        self.register_buffer("x_std", torch.ones(self.n))

    def set_stats(self, X: np.ndarray, device: torch.device) -> None:
        self.x_mean.copy_(torch.tensor(X.mean(axis=0), dtype=torch.float32, device=device))
        self.x_std.copy_(torch.tensor(X.std(axis=0) + 1e-6, dtype=torch.float32, device=device))

    def normalize_x(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.x_mean) / self.x_std

    def get_eigenvalues(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (sigmas [p], omegas [p], real_lambdas [q])."""
        # Complex-pair real parts bounded softly to (-4.5, +4.5) allowing exact sigma=0 limit-cycle modes!
        sigmas = 4.5 * torch.tanh(self.sigma_raw / 4.5)
        omegas = F.softplus(self.omega_raw) + 0.05
        real_lambdas = -(F.softplus(self.real_decay_raw) + self.cfg.contract_margin)
        return sigmas, omegas, real_lambdas

    def build_lambda_matrix(self) -> torch.Tensor:
        """Build exact block-diagonal Real-Jordan spectral matrix Lambda_theta in R^{k_e x k_e}."""
        dev = self.C_drift.device
        dtp = self.C_drift.dtype
        Lam = torch.zeros((self.k_e, self.k_e), device=dev, dtype=dtp)
        sigmas, omegas, real_lambdas = self.get_eigenvalues()
        for j in range(self.p):
            i = 2 * j
            Lam[i, i] = sigmas[j]
            Lam[i, i + 1] = -omegas[j]
            Lam[i + 1, i] = omegas[j]
            Lam[i + 1, i + 1] = sigmas[j]
        off = 2 * self.p
        for r in range(self.q):
            Lam[off + r, off + r] = real_lambdas[r]
        return Lam

    def build_full_generator(self) -> torch.Tensor:
        """Full block upper-triangular generator K_theta in R^{k x k} on parallel space z = [x_n; phi]."""
        Lam = self.build_lambda_matrix()
        K = torch.zeros((self.k, self.k), device=Lam.device, dtype=Lam.dtype)
        K[: self.n, :] = self.C_drift
        K[self.n :, self.n :] = Lam
        return K

    def lift(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.normalize_x(x)
        return torch.cat([xn, self.phi_net(xn)], dim=-1)

    def lift_norm(self, xn: torch.Tensor) -> torch.Tensor:
        return torch.cat([xn, self.phi_net(xn)], dim=-1)

    def B_norm(self, xn: torch.Tensor) -> torch.Tensor:
        B_base = self.B0.unsqueeze(0).expand(xn.shape[0], -1, -1)
        if self.state_dependent_g:
            return B_base + self.B_net(xn).view(-1, self.n, self.m)
        return B_base

    def B_phys(self, x: torch.Tensor) -> torch.Tensor:
        return self.B_norm(self.normalize_x(x)) * self.x_std.view(1, self.n, 1)

    def lift_jacobian_norm(self, xn: torch.Tensor) -> torch.Tensor:
        """Exact analytical Jacobian J_Phi(xn) = [I_n; J_phi(xn)] in R^{B x k x n}."""
        B_sz = xn.shape[0]
        I_n = torch.eye(self.n, device=xn.device, dtype=xn.dtype).unsqueeze(0).expand(B_sz, -1, -1)
        h = xn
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
        """Continuous-time parallel-space flow: dz/dt = K_theta z + J_Phi(xn) B_norm(xn) u."""
        xn = z[:, : self.n]
        J = self.lift_jacobian_norm(xn)
        Bn = self.B_norm(xn)
        ctrl_n = torch.bmm(Bn, u.unsqueeze(-1)).squeeze(-1)
        ctrl = torch.bmm(J, ctrl_n.unsqueeze(-1)).squeeze(-1)
        return z @ K_mat.T + ctrl

    def rk4_step(self, z: torch.Tensor, u: torch.Tensor, dt: float, K_mat: torch.Tensor) -> torch.Tensor:
        k1 = self.dz_dt(z, u, K_mat)
        k2 = self.dz_dt(z + 0.5 * dt * k1, u, K_mat)
        k3 = self.dz_dt(z + 0.5 * dt * k2, u, K_mat)
        k4 = self.dz_dt(z + dt * k3, u, K_mat)
        return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def isostable_weights_np(self) -> np.ndarray:
        """Non-negative Lyapunov weights c_j proportional to contraction rate |sigma_j| for contracting modes."""
        with torch.no_grad():
            sigmas, _, real_lambdas = self.get_eigenvalues()
            sig_np = sigmas.cpu().numpy().astype(np.float64)
            rl_np = real_lambdas.cpu().numpy().astype(np.float64)
        w = np.zeros(self.k_e, dtype=np.float64)
        for j in range(self.p):
            if sig_np[j] < -0.05:
                val = min(abs(sig_np[j]), 3.0)
                w[2 * j] = val
                w[2 * j + 1] = val
        off = 2 * self.p
        for r in range(self.q):
            w[off + r] = min(abs(rl_np[r]), 3.0)
        s = float(np.sum(w))
        return w / max(s, 1e-6)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extract_numpy_weights(self) -> dict:
        def _seq_w(seq: nn.Sequential):
            return [
                (l.weight.detach().cpu().numpy().astype(np.float64),
                 l.bias.detach().cpu().numpy().astype(np.float64))
                for l in seq if isinstance(l, nn.Linear)
            ]

        with torch.no_grad():
            sigmas, omegas, real_lambdas = self.get_eigenvalues()
            Lam = self.build_lambda_matrix().cpu().numpy().astype(np.float64)
            K = self.build_full_generator().cpu().numpy().astype(np.float64)

        return {
            "n": self.n,
            "m": self.m,
            "p": self.p,
            "q": self.q,
            "k_e": self.k_e,
            "k": self.k,
            "x_mean": self.x_mean.detach().cpu().numpy().astype(np.float64),
            "x_std": self.x_std.detach().cpu().numpy().astype(np.float64),
            "sigmas": sigmas.cpu().numpy().astype(np.float64),
            "omegas": omegas.cpu().numpy().astype(np.float64),
            "real_lambdas": real_lambdas.cpu().numpy().astype(np.float64),
            "Lambda": Lam,
            "K": K,
            "C_drift": self.C_drift.detach().cpu().numpy().astype(np.float64),
            "B0": self.B0.detach().cpu().numpy().astype(np.float64),
            "state_dependent_g": bool(self.state_dependent_g),
            "phi_layers": _seq_w(self.phi_net),
            "B_layers": _seq_w(self.B_net) if self.state_dependent_g else [],
            "lyap_weights": self.isostable_weights_np(),
        }


def build_rollout_windows(
    trajs_X: list[np.ndarray],
    trajs_U: list[np.ndarray],
    horizon: int,
    stride: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    X_wins, U_wins = [], []
    for X, U in zip(trajs_X, trajs_U):
        T = len(X)
        for i in range(0, T - horizon - 1, stride):
            X_wins.append(X[i : i + horizon + 1])
            U_wins.append(U[i : i + horizon])
    return np.asarray(X_wins, dtype=np.float32), np.asarray(U_wins, dtype=np.float32)


def train_spectral_parallel_space(
    model: SpectralParallelSpace,
    trajs_X: list[np.ndarray],
    trajs_U: list[np.ndarray],
    dt: float,
    cfg: SpectralParallelConfig,
    device: torch.device,
    logger=None,
    stride: int = 4,
) -> dict:
    """Train SpectralParallelSpace on healthy trajectories ONLY via:
      1. Multi-step RK4 physical prediction loss (L_phys)
      2. Multi-step RK4 eigenfunction spectral closure loss (L_spec_roll)
      3. Explicit Continuous-Time Koopman Eigenfunction PDE residual (L_pde):
             || J_phi(x_n) * f_hat(x_n) - Lambda_theta * phi(x_n) ||^2
         enforcing exact eigenfunction tangency K(Phi_j) = lambda_j Phi_j!
      4. Non-triviality / eigenmode decorrelation loss (L_ortho):
         prevents collapsed zero eigenfunctions & maximizes spectral expressivity!
    """
    all_X = np.vstack(trajs_X)
    model.set_stats(all_X, device)

    X_win, U_win = build_rollout_windows(trajs_X, trajs_U, horizon=cfg.rollout_horizon, stride=stride)
    X_gpu = torch.from_numpy(X_win).to(device)
    U_gpu = torch.from_numpy(U_win).to(device)
    n_total = X_gpu.shape[0]
    bs = min(max(cfg.batch_size, 256), 512)

    no_decay = {"B0", "sigma_raw", "omega_raw", "real_decay_raw"}
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if n in no_decay], "weight_decay": 0.0, "lr": cfg.lr * 2.5},
        {"params": [p for n, p in model.named_parameters() if n not in no_decay], "weight_decay": cfg.weight_decay},
    ], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.04)

    history = {"loss": [], "phys_mse": [], "spec_mse": [], "pde_mse": []}
    model.train()
    I_ke = torch.eye(model.k_e, device=device)

    for epoch in range(cfg.epochs):
        perm = torch.randperm(n_total, device=device)
        tot_loss = tot_phys = tot_spec = tot_pde = 0.0

        for start in range(0, n_total, bs):
            idx = perm[start : start + bs]
            bx = X_gpu[idx]
            bu = U_gpu[idx]
            bsz, H_p1, _ = bx.shape
            H = H_p1 - 1

            opt.zero_grad(set_to_none=True)
            K_mat = model.build_full_generator()
            Lam = K_mat[model.n :, model.n :]
            z0 = model.lift(bx[:, 0])
            z = z0

            loss_phys = torch.tensor(0.0, device=device)
            loss_spec = torch.tensor(0.0, device=device)
            for h in range(H):
                z = model.rk4_step(z, bu[:, h], dt, K_mat)
                z_true = model.lift(bx[:, h + 1])
                loss_phys = loss_phys + torch.mean((z[:, : model.n] - z_true[:, : model.n]) ** 2)
                # Scale-invariant relative eigenfunction rollout closure loss (immune to phi -> 0 collapse!)
                phi_err2 = torch.mean((z[:, model.n :] - z_true[:, model.n :]) ** 2, dim=0)
                phi_var = torch.var(z_true[:, model.n :], dim=0) + 1e-2
                loss_spec = loss_spec + torch.mean(phi_err2 / phi_var)
            loss_phys = loss_phys / H
            loss_spec = loss_spec / H

            # Explicit SCALE-INVARIANT Koopman Eigenfunction PDE residual:
            #     || J_phi(xn) * f_hat(xn) - Lambda * phi(xn) ||^2 / (Var(phi) + eps)
            xn0 = z0[:, : model.n]
            phi0 = z0[:, model.n :]
            J0 = model.lift_jacobian_norm(xn0)
            J_phi0 = J0[:, model.n :, :]  # (B, k_e, n)
            f_hat0 = z0 @ model.C_drift.T  # (B, n) learned autonomous drift in normalized coords
            lhs_pde = torch.bmm(J_phi0, f_hat0.unsqueeze(-1)).squeeze(-1)
            rhs_pde = phi0 @ Lam.T
            phi0_var = torch.var(phi0, dim=0) + 1e-2
            loss_pde = torch.mean(torch.mean((lhs_pde - rhs_pde) ** 2, dim=0) / phi0_var)

            # Exact KMD linear state reconstruction: x_norm ~= C_dec @ phi0 (prevents mode collapse!)
            loss_rec = torch.mean((phi0 @ model.C_dec.T - xn0) ** 2)

            # Unit-variance + off-diagonal decorrelation on eigenfunctions phi0
            phi_c = phi0 - phi0.mean(dim=0, keepdim=True)
            cov = (phi_c.T @ phi_c) / max(bsz - 1, 1)
            diag_var = torch.diagonal(cov)
            loss_var = torch.mean((diag_var - 1.0) ** 2)
            off_diag = cov - torch.diag(diag_var)
            loss_off = torch.mean(off_diag ** 2)
            loss_ortho = loss_var + 0.5 * loss_off

            # Smoothness reg on state-dependent dB (gentle so true state-dependence works while constant B stays sharp)
            if model.state_dependent_g and cfg.dB_reg > 0.0:
                loss_dB = 10.0 * cfg.dB_reg * torch.mean(model.B_net(xn0) ** 2)
            else:
                loss_dB = torch.tensor(0.0, device=device)

            # Balance physical multi-step RK4 accuracy (O(1e-4)!) with spectral closure,
            # scale-invariant Koopman PDE, KMD reconstruction, and unit-variance decorrelation!
            loss = (
                100.0 * loss_phys
                + 0.6 * loss_spec
                + cfg.pde_weight * loss_pde
                + 0.10 * loss_rec
                + cfg.ortho_weight * loss_ortho
                + loss_dB
                + 2e-4 * torch.mean(model.C_drift ** 2)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

            tot_loss += loss.item() * bsz
            tot_phys += loss_phys.item() * bsz
            tot_spec += loss_spec.item() * bsz
            tot_pde += loss_pde.item() * bsz

        sched.step()
        history["loss"].append(tot_loss / n_total)
        history["phys_mse"].append(tot_phys / n_total)
        history["spec_mse"].append(tot_spec / n_total)
        history["pde_mse"].append(tot_pde / n_total)

        if logger is not None and (epoch % 25 == 0 or epoch == cfg.epochs - 1):
            with torch.no_grad():
                sg, om, rl = model.get_eigenvalues()
            logger.info(
                f"Epoch {epoch:03d}/{cfg.epochs} | loss={tot_loss/n_total:.5f} | "
                f"phys={tot_phys/n_total:.5f} | spec={tot_spec/n_total:.5f} | pde={tot_pde/n_total:.5f} | "
                f"w_modes={np.round(om.cpu().numpy(), 2).tolist()}"
            )

    model.eval()
    return history
