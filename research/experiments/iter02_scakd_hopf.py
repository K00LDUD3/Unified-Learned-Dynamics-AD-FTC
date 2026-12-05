"""R&D Iteration 2: Physics-Anchored Control-Affine Koopman + Singular SCAKD Flow on Hopf+PI.

Trains ControlAffineKoopman purely on noisy healthy trajectories (no f(x), no B(x), no fault data!)
on RTX 3060 GPU, then evaluates our SINGLE continuous SCAKD synchronization-pullback flow
in closed loop across a degradation severity sweep (alpha_1 in [1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.20])
and compares against:
  1. Nominal Blind Controller (u_base)
  2. Tracking-Error Detector (baseline)
  3. Analytical Oracle Inverse-Dynamics Residual (noisy finite-diff baseline)
  4. Standard Autoencoder SSM Residual Detector (from misc/004, re-evaluated on noisy PI regime)
  5. SCAKD-DiagOnly (singular sync flow, correction disabled - isolates diagnosis)
  6. SCAKD-Unified (SINGULAR flow: simultaneous diagnosis + intrinsic pullback correction!)
  7. Oracle-IRLS (analytical B & exact alpha(t) upper bound)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import exprim.anchor as anchor
import exprim.ledger as ledger
from exprim.echo.logger import Logger
from exprim.echo.sinks import ConsoleSink, FileSink
from exprim.echo.event import Level

from scakd.config import (
    ExperimentConfig,
    FaultConfig,
    HopfPlantConfig,
    KoopmanModelConfig,
    SyncFlowConfig,
    init_project_root,
    validate_or_raise,
)
from scakd.geometry import ams_support, build_effectiveness_matrix
from scakd.koopman import ControlAffineKoopman, train_koopman_model
from scakd.plants import hopf_drift, simulate_hopf
from scakd.sync_flow import SingularSCAKDController


# ---------- Baseline standard SSM (discrete autoencoder, as in misc/004) ----------
class BaselineSSM(nn.Module):
    def __init__(self, state_dim=2, input_dim=3, latent_dim=2, hidden=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, latent_dim))
        self.dec = nn.Sequential(nn.Linear(latent_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, state_dim))
        self.dyn = nn.Sequential(nn.Linear(latent_dim + input_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, latent_dim))
        self.register_buffer("xm", torch.zeros(state_dim))
        self.register_buffer("xs", torch.ones(state_dim))
        self.register_buffer("um", torch.zeros(input_dim))
        self.register_buffer("us", torch.ones(input_dim))

    def set_stats(self, X, U, dev):
        self.xm.copy_(torch.tensor(X.mean(0), dtype=torch.float32, device=dev))
        self.xs.copy_(torch.tensor(X.std(0) + 1e-6, dtype=torch.float32, device=dev))
        self.um.copy_(torch.tensor(U.mean(0), dtype=torch.float32, device=dev))
        self.us.copy_(torch.tensor(U.std(0) + 1e-6, dtype=torch.float32, device=dev))

    def encode(self, x):
        return self.enc((x - self.xm) / self.xs)

    def decode(self, z):
        return self.dec(z) * self.xs + self.xm

    def step(self, z, u):
        return self.dyn(torch.cat([z, (u - self.um) / self.us], dim=-1))


def train_baseline_ssm(trajs_X, trajs_U, device, epochs=60):
    X_t = torch.tensor(np.vstack([x[:-1] for x in trajs_X]), dtype=torch.float32, device=device)
    U_t = torch.tensor(np.vstack([u[:-1] for u in trajs_U]), dtype=torch.float32, device=device)
    X_n = torch.tensor(np.vstack([x[1:] for x in trajs_X]), dtype=torch.float32, device=device)
    m = BaselineSSM(state_dim=X_t.shape[1], input_dim=U_t.shape[1]).to(device)
    m.set_stats(X_t.cpu().numpy(), U_t.cpu().numpy(), device)
    n_tot = X_t.shape[0]
    bs = 1024
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    mse = nn.MSELoss()
    m.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tot, device=device)
        for s in range(0, n_tot, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            z = m.encode(X_t[idx])
            zn = m.encode(X_n[idx])
            loss = mse(m.decode(z), X_t[idx]) + mse(m.step(z, U_t[idx]), zn)
            loss.backward()
            opt.step()
    m.eval()
    return m


@torch.no_grad()
def ssm_score(model: BaselineSSM, Y: np.ndarray, U: np.ndarray, device) -> np.ndarray:
    yt = torch.tensor(Y, dtype=torch.float32, device=device)
    ut = torch.tensor(U, dtype=torch.float32, device=device)
    z = model.encode(yt)
    zp = model.step(z[:-1], ut[:-1])
    err = torch.norm(zp - z[1:], dim=1).cpu().numpy()
    return np.concatenate([[err[0]], err])


def rolling_mean(y: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(y)])
    out = np.empty_like(y)
    for i in range(len(y)):
        a = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[a]) / (i - a + 1)
    return out


def first_crossing(sig: np.ndarray, thr: float, warmup: int, persist: int = 5) -> int | None:
    n = len(sig)
    for i in range(warmup, n - persist + 1):
        if np.all(sig[i : i + persist] > thr):
            return i
    return None


def oracle_residual_signal(tel: dict, cfg: HopfPlantConfig) -> np.ndarray:
    """Analytical inverse-dynamics residual on noisy telemetry (smoothed derivative)."""
    Y = tel["y"]
    t = tel["t"]
    dt = t[1] - t[0]
    # Causal 10-step smoothed finite difference to give oracle a fair shot under noise
    dy = np.zeros_like(Y)
    k = 10
    dy[k:] = (Y[k:] - Y[:-k]) / (k * dt)
    dy[:k] = dy[k]
    drift = np.array([hopf_drift(y, cfg.mu, cfg.omega) for y in Y])
    v_nom = (tel["B"] @ tel["u_base"].T).T
    res = np.linalg.norm(dy - drift - v_nom, axis=1)
    return rolling_mean(res, 40)


def generate_healthy_training_data(cfg: ExperimentConfig) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Generate diverse noisy healthy trajectories covering a neighborhood of the
    operating manifold with independent multi-channel excitation (no fault data!).
    """
    rng = np.random.default_rng(cfg.seed)
    trajs_X, trajs_U = [], []
    n_trajs = cfg.model.n_train_trajs
    for i in range(n_trajs):
        # Diverse initial conditions around operating region
        r0 = rng.uniform(0.15, 1.85)
        th0 = rng.uniform(0.0, 2.0 * np.pi)
        x0 = np.array([r0 * np.cos(th0), r0 * np.sin(th0)])

        if i < n_trajs // 4:
            # Free-drift healthy trajectories (u = 0): cleanly isolates autonomous drift K z
            # from input matrix B(x), breaking closed-loop collinearity!
            tel = simulate_hopf(cfg.plant, fault=None, seed=cfg.seed + 100 + i,
                                x0_override=x0, t_end_override=cfg.model.train_t_end,
                                u_override_fn=lambda _t, _y, _ub: np.zeros(3))
            trajs_X.append(tel["y"])
            trajs_U.append(tel["u_cmd"])
        else:
            # Healthy closed-loop + strong independent zero-mean multi-channel excitation
            freqs = rng.uniform(0.4, 4.0, size=(3, 3))
            phases = rng.uniform(0.0, 2 * np.pi, size=(3, 3))
            amps = rng.uniform(0.20, 0.40, size=(3, 3))

            def u_exc(t_now, _y, u_base, fr=freqs, ph=phases, am=amps):
                dither = np.sum(am * np.sin(fr * t_now + ph), axis=1)
                return u_base + dither

            rad_scale = rng.uniform(0.35, 0.78)
            pcfg = cfg.plant.replace(demand_fraction_of_healthy_ams=rad_scale)
            tel = simulate_hopf(pcfg, fault=None, seed=cfg.seed + 100 + i,
                                x0_override=x0, t_end_override=cfg.model.train_t_end,
                                u_override_fn=u_exc)
            trajs_X.append(tel["y"])
            trajs_U.append(tel["u_cmd"])

    return trajs_X, trajs_U


def make_oracle_irls_hook(B: np.ndarray, alpha_fn, u_max: float):
    """Upper-bound oracle with exact analytical B, exact alpha(t), and exact redistributed pullback."""
    def hook(t, dt, y, x_ref, v_base, u_base):
        a = alpha_fn(t)
        B_eff = B * a.reshape(1, -1)
        m_dim = B.shape[1]
        v_rem = v_base.copy()
        u = np.zeros(m_dim, dtype=np.float64)
        free = np.ones(m_dim, dtype=bool)
        for _ in range(m_dim):
            idx = np.where(free)[0]
            if idx.size == 0:
                break
            Bf = B_eff[:, idx]
            u_free = Bf.T @ np.linalg.solve(Bf @ Bf.T + 1e-6 * np.eye(2), v_rem)
            if float(np.max(np.abs(u_free))) <= u_max + 1e-9:
                u[idx] = np.clip(u_free, -u_max, u_max)
                break
            wl = int(np.argmax(np.abs(u_free)))
            wc = int(idx[wl])
            u_sat = float(np.sign(u_free[wl]) * u_max)
            u[wc] = u_sat
            free[wc] = False
            v_rem = v_rem - B_eff[:, wc] * u_sat
        return np.clip(u, -u_max, u_max), {}
    return hook


def main() -> None:
    root = init_project_root()
    runs_dir = anchor.paths.from_root("runs", "iter02_scakd_hopf")
    runs_dir.mkdir(parents=True, exist_ok=True)

    cfg = ExperimentConfig(
        name="iter02_scakd_hopf",
        seed=42,
        plant=HopfPlantConfig(
            demand_fraction_of_healthy_ams=0.65,
            kp=4.0,
            ki=2.5,
            meas_noise_std=0.015,
            proc_noise_std=0.005,
            t_end=70.0,
        ),
        fault=FaultConfig(t_fault=25.0, ramp_time=15.0, degrade_channels=[0], target_alphas=[0.25]),
        model=KoopmanModelConfig(
            state_dim=2,
            n_actuators=3,
            lift_dim=10,
            hidden_dim=64,
            n_hidden=2,
            state_dependent_g=True,
            n_train_trajs=24,
            train_t_end=25.0,
            rollout_horizon=10,
            epochs=80,
            lr=2e-3,
            spectral_reg=1e-3,
            device="cuda",
        ),
        sync=SyncFlowConfig(
            observer_gain_L=8.0,
            gamma_alpha=4.5,
            gamma_w=5.0,
            sigma_w=0.02,
            alpha_min=0.05,
            use_disturbance_observer=True,
            use_ams_homotopy=True,
            ams_homotopy_margin=0.98,
            diag_alpha_threshold=0.92,
            diag_persist=15,
        ),
    )
    validate_or_raise(cfg)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if (cfg.model.device == "cuda" and torch.cuda.is_available()) else "cpu")

    with ledger.ExperimentManager(runs_dir=runs_dir) as manager:
        # ---- Run 0: Train CA-KND and Baseline SSM purely on healthy noisy data ----
        run_train = manager.create_run(cfg, name="0000_train_models", tags=["iter02", "train", "koopman"], auto_snapshot=False)
        log = Logger(
            run_id=run_train.run_id,
            module="iter02_train",
            sinks=[
                ConsoleSink(min_level=Level.INFO),
                FileSink(path=run_train.logs_path(), min_level=Level.DEBUG),
                FileSink(path=run_train.metrics_path(), min_level=Level.INFO),
            ],
        )
        run_train.attach_logger(log)
        log.info(f"Using device={device}. Generating {cfg.model.n_train_trajs} noisy healthy trajectories...")

        trajs_X, trajs_U = generate_healthy_training_data(cfg)
        koopman = ControlAffineKoopman(cfg.model).to(device)
        hist = train_koopman_model(koopman, trajs_X, trajs_U, cfg.plant.dt, cfg.model, device, logger=log)

        # Inspect learned B_phys vs true B (purely for verification; training never saw B!)
        B_true = build_effectiveness_matrix(cfg.plant.angles_deg)
        with torch.no_grad():
            x_probe = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=torch.float32, device=device)
            B_learned = koopman.B_phys(x_probe).mean(dim=0).cpu().numpy()
        B_err = float(np.linalg.norm(B_learned - B_true) / np.linalg.norm(B_true))
        log.info(f"Learned B_phys relative Frobenius error vs true B: {B_err:.4f}")
        log.info(f"True B:\n{np.round(B_true, 3)}\nLearned B_phys (avg):\n{np.round(B_learned, 3)}")

        log.info("Training Baseline discrete SSM on identical healthy trajectories...")
        base_ssm = train_baseline_ssm(trajs_X, trajs_U, device, epochs=60)

        ad_train = ledger.paths.artifacts_dir(run_train.run_dir)
        ad_train.mkdir(parents=True, exist_ok=True)
        torch.save(koopman.state_dict(), ad_train / "koopman.pt")
        torch.save(base_ssm.state_dict(), ad_train / "baseline_ssm.pt")
        run_train.mark_complete()
        log.close()

        # ---- Calibrate healthy thresholds on an unseen healthy run ----
        tel_cal = simulate_hopf(cfg.plant, fault=None, seed=cfg.seed + 500)
        settle_idx = int(np.searchsorted(tel_cal["t"], 10.0))

        sig_track_cal = rolling_mean(np.linalg.norm(tel_cal["y"] - tel_cal["x_ref"], axis=1), 50)
        thr_track = float(sig_track_cal[settle_idx:].mean() + 4.0 * sig_track_cal[settle_idx:].std())

        sig_res_cal = oracle_residual_signal(tel_cal, cfg.plant)
        thr_res = float(sig_res_cal[settle_idx:].mean() + 4.0 * sig_res_cal[settle_idx:].std())

        sig_ssm_cal = rolling_mean(ssm_score(base_ssm, tel_cal["y"], tel_cal["u_base"], device), 40)
        thr_ssm = float(sig_ssm_cal[settle_idx:].mean() + 4.0 * sig_ssm_cal[settle_idx:].std())

        # Also check SCAKD healthy behavior (false-alarm & alpha_hat stability)
        scakd_cal = SingularSCAKDController(koopman, cfg.sync, u_max=cfg.plant.u_max, enable_correction=True)
        tel_scakd_cal = simulate_hopf(cfg.plant, fault=None, seed=cfg.seed + 500, control_hook=scakd_cal.step)
        ah_cal = np.array([d["alpha_hat"] for d in tel_scakd_cal["diag_records"]])
        min_ah_healthy = float(np.min(ah_cal[settle_idx:]))
        # Calibrate SCAKD operational threshold safely below healthy jitter (or cfg.sync.diag_alpha_threshold)
        scakd_thr = min(cfg.sync.diag_alpha_threshold, min_ah_healthy - 0.02)

        # ---- Severity Sweep ----
        alpha_sweep = [1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.20]
        summary_rows = []
        saved_trajs = {}

        for idx, a_target in enumerate(alpha_sweep, start=1):
            fcfg = None if a_target == 1.0 else FaultConfig(
                t_fault=25.0, ramp_time=15.0, degrade_channels=[0], target_alphas=[a_target]
            )
            run_eval = manager.create_run(
                cfg.replace(fault=fcfg if fcfg is not None else FaultConfig(target_alphas=[1.0])),
                name=f"{idx:04d}_alpha_{a_target:.2f}",
                tags=["iter02", "eval", f"alpha_{a_target:.2f}"],
                auto_snapshot=False,
            )
            elog = Logger(
                run_id=run_eval.run_id,
                module="iter02_eval",
                sinks=[
                    ConsoleSink(min_level=Level.INFO),
                    FileSink(path=run_eval.logs_path(), min_level=Level.DEBUG),
                    FileSink(path=run_eval.metrics_path(), min_level=Level.INFO),
                ],
            )
            run_eval.attach_logger(elog)

            eval_seed = cfg.seed + 1000 + idx
            # 1. Blind nominal
            tel_blind = simulate_hopf(cfg.plant, fault=fcfg, seed=eval_seed)

            # 2. SCAKD-Unified (Singular diagnosis + pullback correction!)
            scakd_uni = SingularSCAKDController(
                koopman, cfg.sync.replace(diag_alpha_threshold=scakd_thr),
                u_max=cfg.plant.u_max, enable_correction=True
            )
            tel_scakd = simulate_hopf(cfg.plant, fault=fcfg, seed=eval_seed, control_hook=scakd_uni.step)

            # 3. Oracle-IRLS upper bound
            from scakd.plants import build_alpha_schedule
            a_fn, _ = build_alpha_schedule(3, fcfg)
            tel_oracle = simulate_hopf(
                cfg.plant, fault=fcfg, seed=eval_seed,
                control_hook=make_oracle_irls_hook(B_true, a_fn, cfg.plant.u_max),
            )

            # Compute detection latencies on blind run for baseline detectors
            t = tel_blind["t"]
            tf = tel_blind["t_fault"]
            s_tr = rolling_mean(np.linalg.norm(tel_blind["y"] - tel_blind["x_ref"], axis=1), 50)
            s_or = oracle_residual_signal(tel_blind, cfg.plant)
            s_sm = rolling_mean(ssm_score(base_ssm, tel_blind["y"], tel_blind["u_base"], device), 40)

            def get_lat(sig, thr):
                ci = first_crossing(sig, thr, warmup=settle_idx, persist=10)
                if ci is None:
                    return None, False
                tc = float(t[ci])
                if tc < tf - 1e-9:
                    return None, True  # false alarm
                return tc - tf, False

            lat_tr, fa_tr = get_lat(s_tr, thr_track)
            lat_or, fa_or = get_lat(s_or, thr_res)
            lat_sm, fa_sm = get_lat(s_sm, thr_ssm)

            # SCAKD detection & isolation from its OWN continuous alpha_hat(t)
            ah = np.array([d["alpha_hat"] for d in tel_scakd["diag_records"]])
            lat_scakd, fa_scakd = None, False
            iso_correct = False
            ci_sc = first_crossing(1.0 - np.min(ah, axis=1), 1.0 - scakd_thr, warmup=settle_idx, persist=15)
            if ci_sc is not None:
                tc_sc = float(t[ci_sc])
                if tc_sc < tf - 1e-9:
                    fa_scakd = True
                else:
                    lat_scakd = tc_sc - tf
                    iso_correct = (int(np.argmin(ah[ci_sc])) == 0)

            # Post-ramp steady-state window (t >= 42s) control metrics
            post = t >= 42.0
            rms_blind = float(np.sqrt(np.mean(np.sum((tel_blind["x"][post] - tel_blind["x_ref"][post]) ** 2, axis=1))))
            rms_scakd = float(np.sqrt(np.mean(np.sum((tel_scakd["x"][post] - tel_scakd["x_ref"][post]) ** 2, axis=1))))
            rms_oracle = float(np.sqrt(np.mean(np.sum((tel_oracle["x"][post] - tel_oracle["x_ref"][post]) ** 2, axis=1))))

            sat_blind = float(np.mean(tel_blind["sat_ratio"][post] >= 0.999))
            sat_scakd = float(np.mean(tel_scakd["sat_ratio"][post] >= 0.999))
            sat_oracle = float(np.mean(tel_oracle["sat_ratio"][post] >= 0.999))

            # Blind AMS boundary time
            b_idx = np.where((t >= tf) & (tel_blind["margin_base"] >= 1.0))[0]
            t_boundary_blind = float(t[b_idx[0]] - tf) if b_idx.size else None

            # Alpha estimation RMSE on post-fault window (t >= 25s)
            pf = t >= 25.0
            alpha_mae_ch0 = float(np.mean(np.abs(ah[pf, 0] - tel_scakd["alpha_traj"][pf, 0])))
            alpha_mae_healthy = float(np.mean(np.abs(ah[pf, 1:] - 1.0)))
            final_ah = ah[-1].tolist()

            row = {
                "alpha": a_target,
                "boundary_after_fault_blind": t_boundary_blind,
                "lat_track": lat_tr, "fa_track": fa_tr,
                "lat_oracle_res": lat_or, "fa_oracle_res": fa_or,
                "lat_ssm": lat_sm, "fa_ssm": fa_sm,
                "lat_scakd": lat_scakd, "fa_scakd": fa_scakd,
                "scakd_isolated_ch0": iso_correct,
                "alpha_mae_ch0": alpha_mae_ch0,
                "alpha_mae_healthy": alpha_mae_healthy,
                "final_alpha_hat": final_ah,
                "rms_err_blind": rms_blind,
                "rms_err_scakd": rms_scakd,
                "rms_err_oracle": rms_oracle,
                "sat_frac_blind": sat_blind,
                "sat_frac_scakd": sat_scakd,
                "sat_frac_oracle": sat_oracle,
            }
            summary_rows.append(row)

            elog.metric("rms_err/blind", rms_blind)
            elog.metric("rms_err/scakd", rms_scakd)
            elog.metric("rms_err/oracle", rms_oracle)
            elog.metric("alpha_mae/ch0", alpha_mae_ch0)
            if lat_scakd is not None:
                elog.metric("latency/scakd", lat_scakd)

            elog.info(
                f"alpha={a_target:.2f} | Lat(s): track={lat_tr and round(lat_tr,2)}, orRes={lat_or and round(lat_or,2)}, "
                f"SSM={lat_sm and round(lat_sm,2)}, SCAKD={lat_scakd and round(lat_scakd,2)} (iso={iso_correct}, FA={fa_scakd}) | "
                f"RMS err: blind={rms_blind:.4f} -> SCAKD={rms_scakd:.4f} (oracle={rms_oracle:.4f}) | "
                f"Sat: blind={sat_blind:.2f} -> SCAKD={sat_scakd:.2f} | a_hat_end={np.round(final_ah, 3)}"
            )

            if a_target in (0.40, 0.20):
                saved_trajs[a_target] = (tel_blind, tel_scakd, tel_oracle, ah)

            run_eval.mark_complete()
            elog.close()

        # Save full summary
        out_json = runs_dir / "iter02_summary.json"
        with open(out_json, "w") as f:
            json.dump({"B_rel_error": B_err, "scakd_thr": scakd_thr, "rows": summary_rows}, f, indent=2)

        # ---- Plot publication-quality Iteration 2 synthesis figure ----
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))

        # (a) Continuous alpha_hat(t) tracking & isolation for alpha=0.40 (physically recoverable!)
        tel_b, tel_s, tel_o, ah = saved_trajs[0.40]
        t = tel_s["t"]
        axs[0, 0].plot(t, tel_s["alpha_traj"][:, 0], "k--", lw=2, label=r"True $\alpha_1(t)$")
        axs[0, 0].plot(t, ah[:, 0], "r-", lw=2, label=r"SCAKD $\hat{\alpha}_1(t)$ (degraded)")
        axs[0, 0].plot(t, ah[:, 1], "b-", lw=1.4, alpha=0.8, label=r"SCAKD $\hat{\alpha}_2(t)$ (healthy)")
        axs[0, 0].plot(t, ah[:, 2], "g-", lw=1.4, alpha=0.8, label=r"SCAKD $\hat{\alpha}_3(t)$ (healthy)")
        axs[0, 0].axvline(25.0, color="gray", ls=":", label="Fault onset (25s)")
        axs[0, 0].set_ylim(0.1, 1.08)
        axs[0, 0].set_xlabel("Time (s)")
        axs[0, 0].set_ylabel(r"Actuator effectiveness $\alpha_i$")
        axs[0, 0].set_title(r"(a) Singular Synchronization: Continuous Isolation ($\alpha_1: 1 \to 0.40$)")
        axs[0, 0].legend(fontsize=8, loc="lower left")
        axs[0, 0].grid(True, alpha=0.4)

        # (b) Closed-loop tracking error timeline: Blind vs SCAKD-Unified vs Oracle
        eb = rolling_mean(np.linalg.norm(tel_b["x"] - tel_b["x_ref"], axis=1), 50)
        es = rolling_mean(np.linalg.norm(tel_s["x"] - tel_s["x_ref"], axis=1), 50)
        eo = rolling_mean(np.linalg.norm(tel_o["x"] - tel_o["x_ref"], axis=1), 50)
        axs[0, 1].plot(t, eb, "r-", lw=2, label="Blind nominal controller")
        axs[0, 1].plot(t, es, "g-", lw=2, label="SCAKD Unified (learned, no f(x) or B)")
        axs[0, 1].plot(t, eo, "k--", lw=1.5, label="Oracle IRLS (exact B & alpha)")
        axs[0, 1].axvline(25.0, color="gray", ls=":")
        axs[0, 1].set_xlabel("Time (s)")
        axs[0, 1].set_ylabel("True tracking error ||x - x_ref|| (rolling)")
        axs[0, 1].set_title(r"(b) Pre-Boundary Fault-Tolerant Tracking ($\alpha_1: 1 \to 0.40$)")
        axs[0, 1].legend(fontsize=8)
        axs[0, 1].grid(True, alpha=0.4)

        # (c) Severity sweep: Post-fault RMS tracking error across all alpha_1
        deg_rows = [r for r in summary_rows if r["alpha"] < 1.0]
        al = [r["alpha"] for r in deg_rows]
        x_pos = np.arange(len(al))
        w_bar = 0.25
        axs[1, 0].bar(x_pos - w_bar, [r["rms_err_blind"] for r in deg_rows], w_bar, color="crimson", label="Blind nominal")
        axs[1, 0].bar(x_pos, [r["rms_err_scakd"] for r in deg_rows], w_bar, color="forestgreen", label="SCAKD Unified")
        axs[1, 0].bar(x_pos + w_bar, [r["rms_err_oracle"] for r in deg_rows], w_bar, color="steelblue", label="Oracle IRLS")
        axs[1, 0].set_xticks(x_pos)
        axs[1, 0].set_xticklabels([f"{a:.2f}" for a in al])
        axs[1, 0].set_xlabel(r"Final actuator 1 effectiveness $\alpha_1$")
        axs[1, 0].set_ylabel("Post-ramp RMS tracking error")
        axs[1, 0].set_title("(c) Closed-Loop FTC Performance Across Severity Sweep")
        axs[1, 0].legend(fontsize=8)
        axs[1, 0].grid(True, alpha=0.4, axis="y")

        # (d) Detection latency comparison (where detected)
        def safe_lat(key):
            return [r[key] if r[key] is not None else np.nan for r in deg_rows]

        axs[1, 1].plot(al, safe_lat("lat_track"), "b-o", lw=1.8, label="Tracking error (4σ)")
        axs[1, 1].plot(al, safe_lat("lat_oracle_res"), "k--^", lw=1.8, label="Oracle analytical residual")
        axs[1, 1].plot(al, safe_lat("lat_ssm"), "m-s", lw=1.8, label="Baseline SSM (misc/004)")
        axs[1, 1].plot(al, safe_lat("lat_scakd"), "g-D", lw=2.2, label="SCAKD Unified (detect + isolate)")
        axs[1, 1].invert_xaxis()
        axs[1, 1].set_xlabel(r"Final actuator 1 effectiveness $\alpha_1$")
        axs[1, 1].set_ylabel("Detection latency after onset (s)")
        axs[1, 1].set_title("(d) Early Detection Latency on Noisy PI-Masked Ramp")
        axs[1, 1].legend(fontsize=8)
        axs[1, 1].grid(True, alpha=0.4)

        fig.tight_layout()
        fig.savefig(root / "reports" / "figures" / "iter02_scakd_hopf.png", dpi=200)
        plt.close(fig)
        print(f"\nIteration 2 complete! Summary saved to {out_json}")


if __name__ == "__main__":
    main()
