"""Takens Delay-Coordinate Control-Affine Koopman (Partial Observability — Zero Velocity Sensors!).

Invokes Takens' Embedding Theorem for controlled nonlinear mechanical systems (e.g., 4D AMB
where eddy-current proximity probes measure ONLY 2D rotor displacement q(t), NEVER velocity dq/dt):
  - Input at time t: causal delay window of position-only measurements and past commands:
        o_t = [ q(t), q(t-d), ..., q(t-(W-1)d),  u(t-1), u(t-d-1), ... ]
  - Physics-anchored delay lifting:
        z_t = Phi_Takens(o_t) = [ q_norm(t) ; psi_theta(o_t) ] in R^{q_dim + l}
    Never observes velocity dq/dt during training OR online inference!
  - Continuous-time lifted control-affine + quadratic dynamics:
        dz/dt = K_theta z + G_theta(q_norm) (alpha * u) + G2 (alpha * u)^2
  - Online: Exact same singular 3-timescale Riemannian synchronization flow runs directly
    in the Takens-reconstructed Koopman space, with SVD subspace pullback onto the active
    rank-r actuation subspace U_r^T G_theta(q_hat)!
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn

from exprim.anchor import BaseConfig
from .config import SyncFlowConfig
from .geometry import ams_support
from .koopman import _mlp
from .sync_flow import _eval_mlp_and_jac_np


@dataclass(frozen=True)
class TakensKoopmanConfig(BaseConfig):
    name: str = "takens_ca_koopman"
    obs_dim: int = 2          # position-only measurements q in R^2
    n_actuators: int = 3
    n_delays: int = 5         # W delay taps of q
    delay_stride: int = 2     # steps between taps (2 * 0.005s = 10ms)
    lift_dim: int = 14        # total z_dim = obs_dim + lift_dim = 16
    hidden_dim: int = 64
    n_hidden: int = 2
    use_quadratic_u: bool = True
    # Training
    rollout_horizon: int = 10
    batch_size: int = 512
    epochs: int = 110
    lr: float = 2e-3
    weight_decay: float = 1e-5
    spectral_reg: float = 1e-3
    device: str = "cuda"


class TakensControlAffineKoopman(nn.Module):
    """Ultra-lightweight (~9k params) Takens delay-coordinate Koopman model."""

    def __init__(self, cfg: TakensKoopmanConfig):
        super().__init__()
        self.cfg = cfg
        self.q_dim = cfg.obs_dim
        self.m = cfg.n_actuators
        self.W = cfg.n_delays
        self.d_stride = cfg.delay_stride
        self.l = cfg.lift_dim
        self.k = self.q_dim + self.l

        # Delay window input: W position taps + (W-1) historical command taps
        self.win_dim = self.W * self.q_dim + (self.W - 1) * self.m
        self.enc = _mlp(self.win_dim, self.l, cfg.hidden_dim, cfg.n_hidden)
        self.K = nn.Parameter(torch.randn(self.k, self.k) * 0.05)

        # Learned lifted control-channel operator G(q_norm) in R^{k x m}
        self.G0 = nn.Parameter(torch.randn(self.k, self.m) * 0.15)
        self.G_net = _mlp(self.q_dim, self.k * self.m, 32, 2)
        nn.init.zeros_(self.G_net[-1].weight)
        nn.init.zeros_(self.G_net[-1].bias)

        self.use_quadratic_u = cfg.use_quadratic_u
        if self.use_quadratic_u:
            self.G2 = nn.Parameter(torch.zeros(self.k, self.m))
        else:
            self.register_buffer("G2", torch.zeros(self.k, self.m))

        self.register_buffer("q_mean", torch.zeros(self.q_dim))
        self.register_buffer("q_std", torch.ones(self.q_dim))

    def set_stats(self, Q: np.ndarray, device: torch.device) -> None:
        self.q_mean.copy_(torch.tensor(Q.mean(axis=0), dtype=torch.float32, device=device))
        self.q_std.copy_(torch.tensor(Q.std(axis=0) + 1e-6, dtype=torch.float32, device=device))

    def norm_q(self, q: torch.Tensor) -> torch.Tensor:
        return (q - self.q_mean) / self.q_std

    def encode_window(self, q_taps: torch.Tensor, u_taps: torch.Tensor) -> torch.Tensor:
        """q_taps: (B, W, q_dim) where index 0 is current t; u_taps: (B, W-1, m)."""
        qn_taps = (q_taps - self.q_mean.view(1, 1, -1)) / self.q_std.view(1, 1, -1)
        B_sz = q_taps.shape[0]
        feat = torch.cat([qn_taps.reshape(B_sz, -1), u_taps.reshape(B_sz, -1)], dim=-1)
        psi = self.enc(feat)
        return torch.cat([qn_taps[:, 0, :], psi], dim=-1)

    def G_op(self, qn: torch.Tensor) -> torch.Tensor:
        G_base = self.G0.unsqueeze(0).expand(qn.shape[0], -1, -1)
        dG = self.G_net(qn).view(-1, self.k, self.m)
        return G_base + dG

    def dz_dt(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        qn = z[:, : self.q_dim]
        G = self.G_op(qn)
        ctrl = torch.bmm(G, u.unsqueeze(-1)).squeeze(-1)
        if self.use_quadratic_u:
            ctrl = ctrl + (u * u) @ self.G2.T
        return z @ self.K.T + ctrl

    def rk4_step(self, z: torch.Tensor, u: torch.Tensor, dt: float) -> torch.Tensor:
        k1 = self.dz_dt(z, u)
        k2 = self.dz_dt(z + 0.5 * dt * k1, u)
        k3 = self.dz_dt(z + 0.5 * dt * k2, u)
        k4 = self.dz_dt(z + dt * k3, u)
        return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extract_numpy_weights(self) -> dict:
        def _seq(seq: nn.Sequential):
            return [
                (l.weight.detach().cpu().numpy().astype(np.float64),
                 l.bias.detach().cpu().numpy().astype(np.float64))
                for l in seq if isinstance(l, nn.Linear)
            ]
        return {
            "q_dim": self.q_dim, "m": self.m, "W": self.W, "d_stride": self.d_stride,
            "l": self.l, "k": self.k,
            "q_mean": self.q_mean.detach().cpu().numpy().astype(np.float64),
            "q_std": self.q_std.detach().cpu().numpy().astype(np.float64),
            "K": self.K.detach().cpu().numpy().astype(np.float64),
            "G0": self.G0.detach().cpu().numpy().astype(np.float64),
            "G2": self.G2.detach().cpu().numpy().astype(np.float64),
            "use_quadratic_u": bool(self.use_quadratic_u),
            "enc_layers": _seq(self.enc),
            "G_layers": _seq(self.G_net),
        }


def build_takens_windows(
    trajs_Q: list[np.ndarray],
    trajs_U: list[np.ndarray],
    W: int,
    d_stride: int,
    horizon: int,
    step_stride: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build multi-step rollout windows using ONLY position Q and commands U."""
    min_hist = (W - 1) * d_stride
    Q_taps_all, U_taps_all, U_fut_all = [], [], []
    # We store delay taps at every horizon step h = 0..H so encoder can target z_true(h)
    for Q, U in zip(trajs_Q, trajs_U):
        T = len(Q)
        for t0 in range(min_hist + 1, T - horizon - 1, step_stride):
            qt_seq = np.empty((horizon + 1, W, Q.shape[1]), dtype=np.float32)
            ut_seq = np.empty((horizon + 1, W - 1, U.shape[1]), dtype=np.float32)
            for h in range(horizon + 1):
                tc = t0 + h
                for j in range(W):
                    qt_seq[h, j] = Q[tc - j * d_stride]
                for j in range(W - 1):
                    # Average command over lag interval [tc - (j+1)*d_stride, tc - j*d_stride)
                    a = tc - (j + 1) * d_stride
                    b = tc - j * d_stride
                    ut_seq[h, j] = U[a:b].mean(axis=0)
            Q_taps_all.append(qt_seq)
            U_taps_all.append(ut_seq)
            U_fut_all.append(U[t0 : t0 + horizon])
    return (
        np.asarray(Q_taps_all, dtype=np.float32),
        np.asarray(U_taps_all, dtype=np.float32),
        np.asarray(U_fut_all, dtype=np.float32),
    )


def train_takens_koopman(
    model: TakensControlAffineKoopman,
    trajs_Q: list[np.ndarray],
    trajs_U: list[np.ndarray],
    dt: float,
    cfg: TakensKoopmanConfig,
    device: torch.device,
    logger=None,
) -> dict:
    """Train Takens-SCAKD purely on noisy healthy position-only telemetry (ZERO velocities!)."""
    model.set_stats(np.vstack(trajs_Q), device)
    Qt, Ut, Uf = build_takens_windows(
        trajs_Q, trajs_U, W=cfg.n_delays, d_stride=cfg.delay_stride,
        horizon=cfg.rollout_horizon, step_stride=4,
    )
    Qt_g = torch.from_numpy(Qt).to(device)
    Ut_g = torch.from_numpy(Ut).to(device)
    Uf_g = torch.from_numpy(Uf).to(device)
    n_tot = Qt_g.shape[0]
    bs = max(cfg.batch_size, 1024)

    no_decay = {"G0", "G2"}
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if n in no_decay], "weight_decay": 0.0},
        {"params": [p for n, p in model.named_parameters() if n not in no_decay], "weight_decay": cfg.weight_decay},
    ], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)

    hist = {"loss": [], "pos_mse": [], "lift_mse": []}
    model.train()
    for ep in range(cfg.epochs):
        perm = torch.randperm(n_tot, device=device)
        tot_l, tot_p, tot_z = 0.0, 0.0, 0.0
        for s in range(0, n_tot, bs):
            idx = perm[s : s + bs]
            bq, bu_t, bu_f = Qt_g[idx], Ut_g[idx], Uf_g[idx]
            bsz = bq.shape[0]
            H = bu_f.shape[1]
            opt.zero_grad(set_to_none=True)
            z = model.encode_window(bq[:, 0], bu_t[:, 0])
            lp = torch.tensor(0.0, device=device)
            lz = torch.tensor(0.0, device=device)
            for h in range(H):
                z = model.rk4_step(z, bu_f[:, h], dt)
                zt = model.encode_window(bq[:, h + 1], bu_t[:, h + 1])
                lp = lp + torch.mean((z[:, : model.q_dim] - zt[:, : model.q_dim]) ** 2)
                lz = lz + torch.mean((z[:, model.q_dim :] - zt[:, model.q_dim :]) ** 2)
            lp = lp / H
            lz = lz / H
            # Prevent latent collapse while regularizing K and state-dependent dG
            qn0 = model.norm_q(bq[:, 0, 0])
            dG0 = model.G_net(qn0)
            loss = lp + 0.35 * lz + cfg.spectral_reg * torch.mean(model.K ** 2) + 2e-3 * torch.mean(dG0 ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot_l += loss.item() * bsz
            tot_p += lp.item() * bsz
            tot_z += lz.item() * bsz
        sched.step()
        hist["loss"].append(tot_l / n_tot)
        hist["pos_mse"].append(tot_p / n_tot)
        hist["lift_mse"].append(tot_z / n_tot)
        if logger is not None and (ep % 20 == 0 or ep == cfg.epochs - 1):
            logger.metric("takens/loss", tot_l / n_tot, step=ep)
            logger.metric("takens/pos_mse", tot_p / n_tot, step=ep)
            logger.info(f"Takens Epoch {ep:03d}/{cfg.epochs} | loss={tot_l/n_tot:.6f} | pos_mse={tot_p/n_tot:.6f} | lift_mse={tot_z/n_tot:.6f}")

    model.eval()
    return hist


class TakensSingularSCAKDController:
    """Position-only (ZERO velocity sensor!) Singular SCAKD flow via Takens delay embedding."""

    def __init__(
        self,
        model: TakensControlAffineKoopman,
        cfg: SyncFlowConfig,
        u_max: float = 0.90,
        act_rank: int = 2,
        enable_correction: bool = True,
    ):
        self.cfg = cfg
        self.u_max = float(u_max)
        self.act_rank = act_rank
        self.enable_correction = enable_correction

        w = model.extract_numpy_weights()
        self.q_dim: int = w["q_dim"]
        self.m: int = w["m"]
        self.W: int = w["W"]
        self.d_stride: int = w["d_stride"]
        self.k: int = w["k"]
        self.q_mean = w["q_mean"]
        self.q_std = w["q_std"]
        self.K = w["K"]
        self.G0 = w["G0"]
        self.G2 = w["G2"]
        self.use_quadratic_u = w["use_quadratic_u"]
        self.enc_layers = w["enc_layers"]
        self.G_layers = w["G_layers"]

        # Active actuation subspace basis U_w in R^{k x act_rank} for additive disturbance w_hat
        U_g, _, _ = np.linalg.svd(self.G0, full_matrices=False)
        self.U_w = U_g[:, : self.act_rank]  # (k, r)
        self.use_w = cfg.use_disturbance_observer
        self.p_dim = self.m + (self.act_rank if self.use_w else 0)

        eig_max = float(np.max(np.real(np.linalg.eigvals(self.K))))
        self.L = max(cfg.observer_gain_L, eig_max + 2.5)
        self.A_obs = self.K - self.L * np.eye(self.k)
        self._buf_len = (self.W - 1) * self.d_stride + 2
        self._w_z = np.ones(self.k, dtype=np.float64)
        self._w_z[: self.q_dim] = 1.5
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.step_count = 0
        self.q_hist = np.zeros((self._buf_len, self.q_dim), dtype=np.float64)
        self.u_hist = np.zeros((self._buf_len, self.m), dtype=np.float64)
        self.z_hat = np.zeros(self.k, dtype=np.float64)
        self.alpha_raw = np.ones(self.m, dtype=np.float64)
        self.alpha_hat = np.ones(self.m, dtype=np.float64)
        self.w_hat = np.zeros(self.act_rank, dtype=np.float64)
        self.Psi_f = np.zeros((self.k, self.p_dim), dtype=np.float64)
        self.P = np.eye(self.p_dim, dtype=np.float64) * 1.0
        self._diag_counter = np.zeros(self.m, dtype=int)
        self.detected_time: float | None = None
        self.detected_channel: int | None = None

    def _encode_current(self) -> np.ndarray:
        q_taps = np.empty((self.W, self.q_dim), dtype=np.float64)
        u_taps = np.empty((self.W - 1, self.m), dtype=np.float64)
        for j in range(self.W):
            q_taps[j] = (self.q_hist[-1 - j * self.d_stride] - self.q_mean) / self.q_std
        for j in range(self.W - 1):
            a = self._buf_len - 1 - (j + 1) * self.d_stride
            b = self._buf_len - 1 - j * self.d_stride
            u_taps[j] = self.u_hist[a:b].mean(axis=0)
        feat = np.concatenate([q_taps.reshape(-1), u_taps.reshape(-1)])
        psi, _ = _eval_mlp_and_jac_np(feat, self.enc_layers, need_jac=False)
        return np.concatenate([q_taps[0], psi])

    def _G_at(self, qn: np.ndarray) -> np.ndarray:
        dG, _ = _eval_mlp_and_jac_np(qn, self.G_layers, need_jac=False)
        return self.G0 + dG.reshape(self.k, self.m)

    def _subspace_pullback(self, G_hat: np.ndarray, u_base: np.ndarray) -> tuple[np.ndarray, float]:
        """Coordinate-invariant SVD subspace Exact-RPI pullback in Takens latent space."""
        U_g, _, _ = np.linalg.svd(G_hat, full_matrices=False)
        U_r = U_g[:, : self.act_rank]  # (k, r)
        B_lat = U_r.T @ G_hat          # (r, m)
        B2_lat = U_r.T @ self.G2 if self.use_quadratic_u else np.zeros_like(B_lat)

        v_nom = B_lat @ u_base + (B2_lat @ (u_base * u_base) if self.use_quadratic_u else 0.0)
        vnorm = float(np.linalg.norm(v_nom))
        h = ams_support(B_lat, self.alpha_hat, self.u_max, v_nom / max(vnorm, 1e-12)) if vnorm > 1e-12 else 1.0
        mu_hat = (vnorm / h) if h > 1e-12 else float("inf")

        if np.all(self.alpha_hat > 0.985):
            return u_base.copy(), mu_hat

        v_target = v_nom.copy()
        if self.cfg.use_ams_homotopy and mu_hat > self.cfg.ams_homotopy_margin:
            v_target = v_nom * (self.cfg.ams_homotopy_margin / mu_hat)

        B_eff = B_lat * self.alpha_hat.reshape(1, -1)
        I_r = np.eye(self.act_rank, dtype=np.float64)
        reg = self.cfg.pullback_reg

        # Exact-RPI in latent actuation subspace
        v_rem = v_target.copy()
        u = np.zeros(self.m, dtype=np.float64)
        free = np.ones(self.m, dtype=bool)
        for _ in range(self.m):
            idx = np.where(free)[0]
            if idx.size == 0:
                break
            Bf = B_eff[:, idx]
            u_free = Bf.T @ np.linalg.solve(Bf @ Bf.T + reg * I_r, v_rem)
            if float(np.max(np.abs(u_free))) <= self.u_max + 1e-9:
                u[idx] = np.clip(u_free, -self.u_max, self.u_max)
                break
            wl = int(np.argmax(np.abs(u_free)))
            wc = int(idx[wl])
            u[wc] = float(np.sign(u_free[wl]) * self.u_max)
            free[wc] = False
            v_rem = v_rem - B_eff[:, wc] * u[wc]

        if self.use_quadratic_u:
            a = self.alpha_hat
            for _ in range(2):
                au = a * u
                dv = v_target - (B_lat @ au + B2_lat @ (au * au))
                if float(np.linalg.norm(dv)) < 1e-5:
                    break
                B_jac = B_eff + 2.0 * (B2_lat * ((a * a) * u).reshape(1, -1))
                du = B_jac.T @ np.linalg.solve(B_jac @ B_jac.T + reg * I_r, dv)
                u = np.clip(u + 0.75 * du, -self.u_max, self.u_max)

        return np.clip(u, -self.u_max, self.u_max), mu_hat

    def step(
        self,
        t: float,
        dt: float,
        y_meas: np.ndarray,
        x_ref: np.ndarray,
        v_base: np.ndarray,
        u_base: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        """Ignores velocity measurements completely — uses ONLY y_meas[:q_dim] (position)!"""
        q_meas = np.asarray(y_meas[: self.q_dim], dtype=np.float64)

        # Roll causal delay buffers
        self.q_hist[:-1] = self.q_hist[1:]
        self.q_hist[-1] = q_meas
        if self.step_count == 0:
            self.q_hist[:] = q_meas
            self.u_hist[:] = u_base

        self.step_count += 1
        z_obs = self._encode_current()

        if not self.initialized or self.step_count < self._buf_len:
            self.z_hat = z_obs.copy()
            self.u_hist[:-1] = self.u_hist[1:]
            self.u_hist[-1] = u_base
            self.initialized = True
            return u_base.copy(), {
                "t": float(t), "alpha_hat": self.alpha_hat.copy(),
                "mu_hat": 0.0, "e_z_norm": 0.0,
            }

        G_hat = self._G_at(self.z_hat[: self.q_dim])
        e_z = z_obs - self.z_hat

        if self.enable_correction:
            u_cmd, mu_hat = self._subspace_pullback(G_hat, u_base)
        else:
            _, mu_hat = self._subspace_pullback(G_hat, u_base)
            u_cmd = u_base.copy()

        # Three-timescale Riemannian synchronization in Takens-Koopman space
        Phi_u = G_hat * u_cmd.reshape(1, -1)
        if self.use_quadratic_u:
            Phi_u = Phi_u + self.G2 * (2.0 * self.alpha_raw * (u_cmd * u_cmd)).reshape(1, -1)
        Psi_now = np.hstack([Phi_u, self.U_w]) if self.use_w else Phi_u

        self.Psi_f = self.Psi_f + dt * (self.A_obs @ self.Psi_f + Psi_now)
        W_Psi = self.Psi_f * self._w_z[:, None]
        info = self.Psi_f.T @ W_Psi
        grad = W_Psi.T @ e_z

        beta_f = 0.65
        P_next = self.P + dt * (beta_f * self.P - (self.P @ info @ self.P))
        P_next = 0.5 * (P_next + P_next.T)
        evals, evecs = np.linalg.eigh(P_next)
        evals = np.clip(evals, 1e-3, 12.0)
        self.P = (evecs * evals) @ evecs.T

        gamma_vec = np.empty(self.p_dim, dtype=np.float64)
        gamma_vec[: self.m] = self.cfg.gamma_alpha
        if self.use_w:
            gamma_vec[self.m :] = self.cfg.gamma_w

        step_dir = gamma_vec * (self.P @ grad)
        d_alpha = np.clip(step_dir[: self.m], -4.0, 4.0)
        self.alpha_raw = np.clip(self.alpha_raw + dt * d_alpha, self.cfg.alpha_min, 1.04)
        self.alpha_hat = np.minimum(self.alpha_raw, 1.0)
        if self.use_w:
            d_w = np.clip(step_dir[self.m :], -8.0, 8.0) - self.cfg.sigma_w * self.w_hat
            self.w_hat = np.clip(self.w_hat + dt * d_w, -4.0, 4.0)

        au = self.alpha_raw * u_cmd
        ctrl_z = G_hat @ au + (self.G2 @ (au * au) if self.use_quadratic_u else 0.0)
        dist_z = (self.U_w @ self.w_hat) if self.use_w else 0.0
        self.z_hat = self.z_hat + dt * (self.K @ self.z_hat + ctrl_z + dist_z + self.L * e_z)

        # Record applied command into causal delay buffer
        self.u_hist[:-1] = self.u_hist[1:]
        self.u_hist[-1] = u_cmd

        for ch in range(self.m):
            if self.alpha_hat[ch] < self.cfg.diag_alpha_threshold:
                self._diag_counter[ch] += 1
            else:
                self._diag_counter[ch] = 0
        if self.detected_time is None and np.any(self._diag_counter >= self.cfg.diag_persist):
            self.detected_time = float(t)
            self.detected_channel = int(np.argmin(self.alpha_hat))

        return u_cmd, {
            "t": float(t),
            "alpha_hat": self.alpha_hat.copy(),
            "mu_hat": float(mu_hat),
            "e_z_norm": float(np.linalg.norm(e_z)),
        }
