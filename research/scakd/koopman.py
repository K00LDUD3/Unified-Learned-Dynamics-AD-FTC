"""Physics-Anchored Control-Affine Koopman Neural Dynamics (CA-KND).

Architecture (NLD-Assisted ML):
  - Lifting map: z = Phi_theta(x) = [x_norm; psi_theta(x_norm)] in R^{n + l}
    Guarantees exact physical coordinate anchoring (zero coordinate collapse,
    directly resolving Section 6.3 learned-coordinate ambiguity).
  - Autonomous Koopman generator: K_theta in R^{k x k} (linear drift in lifted space).
  - Tangency-preserving per-actuator Lie-derivative fields:
        g_{theta, i}(x) = J_{Phi_theta}(x) @ b_{theta, i}(x) in T_z M
    where B_theta(x) = [b_{theta,1}(x), ..., b_{theta,m}(x)] in R^{n x m} is learned
    purely from healthy telemetry (zero analytical plant drift f(x) or B(x) required!).
  - Continuous-time RK4 rollout training on noisy healthy trajectories.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .config import KoopmanModelConfig


def _mlp(in_dim: int, out_dim: int, hidden: int, n_hidden: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


class ControlAffineKoopman(nn.Module):
    """Physics-anchored continuous-time control-affine Koopman dynamical model."""

    def __init__(self, cfg: KoopmanModelConfig):
        super().__init__()
        self.cfg = cfg
        self.n = cfg.state_dim
        self.m = cfg.n_actuators
        self.l = cfg.lift_dim
        self.k = self.n + self.l

        # Nonlinear lifting observables psi_theta(x_norm)
        self.psi = _mlp(self.n, self.l, cfg.hidden_dim, cfg.n_hidden)
        # Autonomous Koopman generator K in R^{k x k}
        self.K = nn.Parameter(torch.randn(self.k, self.k) * 0.05)

        # Learned physical actuator-channel field B_theta(x_norm) in R^{n x m}
        # Decomposed as base matrix B0 + optional state-dependent nonlinear correction
        self.B0 = nn.Parameter(torch.randn(self.n, self.m) * 0.2)
        self.state_dependent_g = cfg.state_dependent_g
        if self.state_dependent_g:
            self.B_net = _mlp(self.n, self.n * self.m, max(32, cfg.hidden_dim // 2), 2)
            # Initialize residual branch small for stable early training
            nn.init.zeros_(self.B_net[-1].weight)
            nn.init.zeros_(self.B_net[-1].bias)

        # Optional ultra-lightweight quadratic actuator channel B2 (only n*m scalars!)
        # Captures non-affine quadratic actuators such as AMB forces ~ (1 + alpha*u)^2
        self.use_quadratic_u = getattr(cfg, "use_quadratic_u", False)
        if self.use_quadratic_u:
            self.B2 = nn.Parameter(torch.zeros(self.n, self.m))
        else:
            self.register_buffer("B2", torch.zeros(self.n, self.m))

        # Normalization buffers (registered after set_stats)
        self.register_buffer("x_mean", torch.zeros(self.n))
        self.register_buffer("x_std", torch.ones(self.n))

    def set_stats(self, X: np.ndarray, device: torch.device) -> None:
        xm = torch.tensor(X.mean(axis=0), dtype=torch.float32, device=device)
        xs = torch.tensor(X.std(axis=0) + 1e-6, dtype=torch.float32, device=device)
        self.x_mean.copy_(xm)
        self.x_std.copy_(xs)

    def normalize_x(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.x_mean) / self.x_std

    def denormalize_x(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * self.x_std + self.x_mean

    def lift(self, x: torch.Tensor) -> torch.Tensor:
        """Lift physical state x (..., n) -> z = [x_norm; psi(x_norm)] (..., k)."""
        xn = self.normalize_x(x)
        return torch.cat([xn, self.psi(xn)], dim=-1)

    def lift_norm(self, xn: torch.Tensor) -> torch.Tensor:
        return torch.cat([xn, self.psi(xn)], dim=-1)

    def project_x(self, z: torch.Tensor) -> torch.Tensor:
        """Exact physical projection x = C_phys z."""
        return self.denormalize_x(z[..., : self.n])

    def B_norm(self, xn: torch.Tensor) -> torch.Tensor:
        """Learned input-effectiveness matrix in normalized coordinates: (..., n, m)."""
        B_base = self.B0.unsqueeze(0).expand(xn.shape[0], -1, -1)
        if self.state_dependent_g:
            dB = self.B_net(xn).view(-1, self.n, self.m)
            return B_base + dB
        return B_base

    def B_phys(self, x: torch.Tensor) -> torch.Tensor:
        """Learned input-effectiveness matrix in physical coordinates: (..., n, m)."""
        xn = self.normalize_x(x)
        Bn = self.B_norm(xn)
        return Bn * self.x_std.view(1, self.n, 1)

    def lift_jacobian_norm(self, xn: torch.Tensor) -> torch.Tensor:
        """Exact Jacobian d Phi / d x_norm in R^{batch x k x n} via autograd/analytical MLP."""
        # Fast exact analytical Jacobian through Sequential(Linear, Tanh, ..., Linear)
        B_sz = xn.shape[0]
        J = torch.eye(self.n, device=xn.device, dtype=xn.dtype).unsqueeze(0).expand(B_sz, -1, -1)
        h = xn
        J_psi = J
        for layer in self.psi:
            if isinstance(layer, nn.Linear):
                h = layer(h)
                J_psi = torch.matmul(layer.weight.unsqueeze(0), J_psi)
            elif isinstance(layer, nn.Tanh):
                th = torch.tanh(h)
                dtanh = 1.0 - th * th
                h = th
                J_psi = dtanh.unsqueeze(-1) * J_psi
            else:
                raise NotImplementedError(f"Unsupported layer in psi: {type(layer)}")
        return torch.cat([J, J_psi], dim=1)  # (B, k, n)

    def lie_derivative_fields(self, xn: torch.Tensor) -> torch.Tensor:
        """Per-actuator tangent vector fields G_theta(xn) = J_Phi(xn) @ B_norm(xn) in R^{B x k x m}."""
        J = self.lift_jacobian_norm(xn)  # (B, k, n)
        Bn = self.B_norm(xn)             # (B, n, m)
        return torch.bmm(J, Bn)          # (B, k, m)

    def dz_dt(self, z: torch.Tensor, u: torch.Tensor, alpha: torch.Tensor | None = None) -> torch.Tensor:
        """Continuous-time lifted vector field:
            dz/dt = K z + J_Phi(xn) [ B_norm(xn) (alpha * u) + B2 (alpha * u)^2 ]
        """
        xn = z[:, : self.n]
        J = self.lift_jacobian_norm(xn)  # (B, k, n)
        Bn = self.B_norm(xn)             # (B, n, m)
        u_eff = u if alpha is None else (u * alpha)
        ctrl_n = torch.bmm(Bn, u_eff.unsqueeze(-1)).squeeze(-1)  # (B, n)
        if self.use_quadratic_u:
            ctrl_n = ctrl_n + (u_eff * u_eff) @ self.B2.T
        ctrl = torch.bmm(J, ctrl_n.unsqueeze(-1)).squeeze(-1)    # (B, k)
        return z @ self.K.T + ctrl

    def rk4_step(self, z: torch.Tensor, u: torch.Tensor, dt: float,
                 alpha: torch.Tensor | None = None) -> torch.Tensor:
        k1 = self.dz_dt(z, u, alpha)
        k2 = self.dz_dt(z + 0.5 * dt * k1, u, alpha)
        k3 = self.dz_dt(z + 0.5 * dt * k2, u, alpha)
        k4 = self.dz_dt(z + dt * k3, u, alpha)
        return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def extract_numpy_weights(self) -> dict:
        """Export lightweight pure-NumPy weights for ~20 microsecond zero-torch online execution."""
        def _seq_weights(seq: nn.Sequential) -> list[tuple[np.ndarray, np.ndarray]]:
            ws = []
            for layer in seq:
                if isinstance(layer, nn.Linear):
                    ws.append((
                        layer.weight.detach().cpu().numpy().astype(np.float64),
                        layer.bias.detach().cpu().numpy().astype(np.float64),
                    ))
            return ws

        return {
            "n": self.n,
            "m": self.m,
            "l": self.l,
            "k": self.k,
            "x_mean": self.x_mean.detach().cpu().numpy().astype(np.float64),
            "x_std": self.x_std.detach().cpu().numpy().astype(np.float64),
            "K": self.K.detach().cpu().numpy().astype(np.float64),
            "B0": self.B0.detach().cpu().numpy().astype(np.float64),
            "B2": self.B2.detach().cpu().numpy().astype(np.float64),
            "use_quadratic_u": bool(self.use_quadratic_u),
            "state_dependent_g": bool(self.state_dependent_g),
            "psi_layers": _seq_weights(self.psi),
            "B_layers": _seq_weights(self.B_net) if self.state_dependent_g else [],
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def numpy_operators(self, x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (z, K, B_norm, J_phi) as numpy arrays for fast online synchronization."""
        dev = self.x_mean.device
        xt = torch.tensor(x_np, dtype=torch.float32, device=dev).unsqueeze(0)
        xn = self.normalize_x(xt)
        z = self.lift_norm(xn).squeeze(0).cpu().numpy()
        K = self.K.detach().cpu().numpy()
        Bn = self.B_norm(xn).squeeze(0).cpu().numpy()
        J = self.lift_jacobian_norm(xn).squeeze(0).cpu().numpy()
        return z, K, Bn, J


def build_rollout_windows(
    trajs_X: list[np.ndarray],
    trajs_U: list[np.ndarray],
    horizon: int,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice list of healthy trajectories into multi-step training windows."""
    X_wins, U_wins = [], []
    for X, U in zip(trajs_X, trajs_U):
        T = len(X)
        for i in range(0, T - horizon - 1, stride):
            X_wins.append(X[i : i + horizon + 1])
            U_wins.append(U[i : i + horizon])
    return np.asarray(X_wins, dtype=np.float32), np.asarray(U_wins, dtype=np.float32)


def train_koopman_model(
    model: ControlAffineKoopman,
    trajs_X: list[np.ndarray],
    trajs_U: list[np.ndarray],
    dt: float,
    cfg: KoopmanModelConfig,
    device: torch.device,
    logger=None,
    stride: int = 4,
    warmup_b0_frac: float = 0.0,
) -> dict:
    """Train CA-KND purely on healthy trajectories via GPU-resident multi-step RK4 rollout."""
    all_X = np.vstack(trajs_X)
    model.set_stats(all_X, device)

    X_win, U_win = build_rollout_windows(trajs_X, trajs_U, horizon=cfg.rollout_horizon, stride=stride)
    X_gpu = torch.from_numpy(X_win).to(device)
    U_gpu = torch.from_numpy(U_win).to(device)
    n_total = X_gpu.shape[0]
    bs = max(cfg.batch_size, 1024)

    no_decay = {"B0", "B2"}
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if n in no_decay], "weight_decay": 0.0},
        {"params": [p for n, p in model.named_parameters() if n not in no_decay], "weight_decay": cfg.weight_decay},
    ], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)

    history = {"loss": [], "phys_mse": [], "lift_mse": []}
    model.train()
    warmup_epochs = int(round(cfg.epochs * warmup_b0_frac))

    for epoch in range(cfg.epochs):
        # Optional physics-consistent Stage-1 warmup: freeze state-dependent residual B_net
        # so global B0 and autonomous K cleanly decouple before learning spatial variation dB(x).
        if model.state_dependent_g and warmup_epochs > 0:
            req = epoch >= warmup_epochs
            for p in model.B_net.parameters():
                p.requires_grad_(req)
        perm = torch.randperm(n_total, device=device)
        tot_loss = 0.0
        tot_phys = 0.0
        tot_lift = 0.0

        for start in range(0, n_total, bs):
            idx = perm[start : start + bs]
            bx = X_gpu[idx]  # (B, H+1, n)
            bu = U_gpu[idx]  # (B, H, m)
            bsz, H_p1, _ = bx.shape
            H = H_p1 - 1

            opt.zero_grad(set_to_none=True)
            z = model.lift(bx[:, 0])
            loss_phys = torch.tensor(0.0, device=device)
            loss_lift = torch.tensor(0.0, device=device)

            for h in range(H):
                z = model.rk4_step(z, bu[:, h], dt)
                z_true = model.lift(bx[:, h + 1])
                loss_phys = loss_phys + torch.mean((z[:, : model.n] - z_true[:, : model.n]) ** 2)
                loss_lift = loss_lift + torch.mean((z[:, model.n :] - z_true[:, model.n :]) ** 2)

            loss_phys = loss_phys / H
            loss_lift = loss_lift / H
            loss_spec = cfg.spectral_reg * torch.mean(model.K ** 2)
            # Smoothness regularization on state-dependent dB so constant/smooth B(x) is cleanly identified
            dB_reg = getattr(cfg, "dB_reg", 5e-3)
            if model.state_dependent_g and dB_reg > 0.0:
                xn0 = model.normalize_x(bx[:, 0])
                dB0 = model.B_net(xn0)
                loss_dB = dB_reg * torch.mean(dB0 ** 2)
            else:
                loss_dB = torch.tensor(0.0, device=device)
            loss = loss_phys + 0.25 * loss_lift + loss_spec + loss_dB

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

            tot_loss += loss.item() * bsz
            tot_phys += loss_phys.item() * bsz
            tot_lift += loss_lift.item() * bsz

        sched.step()
        avg_loss = tot_loss / n_total
        avg_phys = tot_phys / n_total
        avg_lift = tot_lift / n_total
        history["loss"].append(avg_loss)
        history["phys_mse"].append(avg_phys)
        history["lift_mse"].append(avg_lift)

        if logger is not None and (epoch % 20 == 0 or epoch == cfg.epochs - 1):
            logger.metric("koopman/loss", avg_loss, step=epoch)
            logger.metric("koopman/phys_mse", avg_phys, step=epoch)
            logger.metric("koopman/lift_mse", avg_lift, step=epoch)
            logger.info(
                f"Epoch {epoch:03d}/{cfg.epochs} | loss={avg_loss:.6f} | "
                f"phys_mse={avg_phys:.6f} | lift_mse={avg_lift:.6f}"
            )

    model.eval()
    return history
