"""Track 2 — Iteration 8: System 4 Stress Test — 6D Overactuated Rigid-Body Spacecraft Attitude
(n=6, d=3, m=4 Pyramid Reaction Wheels, Nonlinear Euler Gyroscopic Coupling & MRP Kinematics).

Tests BOTH our methods (Track 1 SCAKD-PF & Track 2 PS-NLD v2) beyond d=2, m=3 into true 3D
4-actuator geometry (m=4 <= d(d+1)/2 = 6), benchmarked head-to-head against:
  1. Blind Nominal
  2. DOB-SMC (Robust non-isolating)
  3. Stitched SSM+CUSUM -> RLS+Exact-RPI (Two-stage data-driven)
  4. Analytical EKF-RPI (Exact Inertia Tensor)
  5. Analytical EKF-RPI (25% Inertia + Off-Diagonal Fuel-Slosh Mismatch!)
  6. Track 1 SCAKD-PF (Zero-equation dense Koopman)
  7. Track 2 PS-NLD v2 (Zero-equation Spectral Parallel Space + SD-CLF-RPI)
  8. Oracle Exact-RPI
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "nld_track"))

import exprim.anchor as anchor
import exprim.ledger as ledger
from exprim.echo.logger import Logger
from exprim.echo.sinks import ConsoleSink, FileSink
from exprim.echo.event import Level

from scakd.baselines import (
    OracleExactRPIController,
    StitchedSSMRLSRPIController,
    calibrate_ssm_cusum,
    compute_audit_metrics,
    train_discrete_ssm,
)
from scakd.config import FaultConfig, KoopmanModelConfig, SyncFlowConfig
from scakd.koopman import ControlAffineKoopman, train_koopman_model
from scakd.plants import build_alpha_schedule
from scakd.sync_flow import SingularSCAKDController

from ps_nld.config import SpectralParallelConfig, SpectralSyncConfig, init_track2_root
from ps_nld.parallel_space import SpectralParallelSpace, train_spectral_parallel_space
from ps_nld.spectral_controller import SpectralParallelController
from ps_nld.stress_plants import (
    GenericAnalyticalEKFRPI,
    GenericDOBSmcController,
    Spacecraft3DConfig,
    build_tetra_rw_matrix,
    simulate_spacecraft,
)


def compute_sc_metrics(tel: dict, fault_time: float | None, post_start: float, u_max: float, ctrl=None, deg_ch: int | None = 0) -> dict:
    t = tel["t"]; dt = float(t[1] - t[0])
    err_vec = tel["x"][:, :3] - tel["x_ref"][:, :3]
    err_norm = np.linalg.norm(err_vec, axis=1)
    t_f = float(fault_time) if fault_time is not None else float(t[-1] + 1.0)
    post = t >= post_start
    after = t >= t_f if fault_time is not None else (t >= 2.0)
    u = tel["u_cmd"]
    rms_post = float(np.sqrt(np.mean(err_norm[post] ** 2)))
    energy_post = float(np.sum(np.sum(u[after] ** 2, axis=1)) * dt)
    du_norm = np.linalg.norm(np.diff(u, axis=0), axis=1)
    tv_post = float(np.sum(du_norm[after[1:]]))

    det_t = getattr(ctrl, "detected_time", None) if ctrl is not None else None
    det_c = getattr(ctrl, "detected_channel", None) if ctrl is not None else None
    if fault_time is not None:
        fa = bool(det_t is not None and det_t < fault_time)
        lat = float(det_t - fault_time) if (det_t is not None and det_t >= fault_time) else None
        if det_t is not None and det_c is None and tel["diag_records"] and "alpha_hat" in tel["diag_records"][-1]:
            det_c = int(np.argmin(tel["diag_records"][-1]["alpha_hat"]))
        iso = bool(det_c == deg_ch) if (det_t is not None and det_t >= fault_time and deg_ch is not None) else False
    else:
        fa = bool(det_t is not None)
        lat = None; iso = None

    a_mae = None
    if tel["diag_records"] and "alpha_hat" in tel["diag_records"][0]:
        ah = np.array([d["alpha_hat"] for d in tel["diag_records"]])
        nr = min(len(ah), len(t))
        pr = t[:nr] >= post_start
        if np.any(pr):
            a_mae = float(np.mean(np.abs(ah[:nr][pr] - tel["alpha_traj"][:nr][pr])))
    return {"rms": rms_post, "energy": energy_post, "tv": tv_post, "fa": fa, "lat": lat, "iso": iso, "alpha_mae": a_mae}


def benchmark_us(step_fn, y, xr, vb, ub, dt: float, n_steps: int = 3000) -> float:
    for k in range(150):
        step_fn(k * dt, dt, y, xr, vb, ub)
    t0 = time.perf_counter()
    for k in range(n_steps):
        step_fn((150 + k) * dt, dt, y, xr, vb, ub)
    return ((time.perf_counter() - t0) / n_steps) * 1e6


def collect_healthy_spacecraft_data(cfg: Spacecraft3DConfig, n_trajs: int = 24, seed: int = 8000):
    """Collect noisy healthy calibration trajectories (ZERO fault data, ZERO equations).
    Includes 6 free-drift coasting runs (u=0, cleanly isolating autonomous Euler gyroscopic
    drift) + 18 multi-sine excited runs across all 4 wheels (breaking u = -Kx collinearity).
    """
    rng = np.random.default_rng(seed)
    trajs_X, trajs_U = [], []
    for k in range(n_trajs):
        x0 = rng.uniform([-0.26, -0.26, -0.26, -0.75, -0.75, -0.75], [0.26, 0.26, 0.26, 0.75, 0.75, 0.75]).tolist()
        amps = (np.array(cfg.ref_amp) * rng.uniform(0.5, 1.4, size=3)).tolist()
        freqs = (np.array(cfg.ref_freq) * rng.uniform(0.7, 1.35, size=3)).tolist()
        kp_k = float(cfg.kp * rng.uniform(0.55, 1.45))
        kd_k = float(cfg.kd * rng.uniform(0.55, 1.45))
        c_k = cfg.replace(x0=x0, ref_amp=amps, ref_freq=freqs, kp=kp_k, kd=kd_k, t_end=18.0)
        if k < 6:
            # Free-drift healthy Euler coasting (u = 0) -> isolates exact gyroscopic drift f(x)!
            tel = simulate_spacecraft(c_k, fault=None, seed=seed + k, u_override_fn=lambda _t, _y, _ub: np.zeros(4))
        else:
            # Rich independent multi-sine excitation across all 4 reaction wheels -> crisp B_acc ID!
            ph = rng.uniform(0, 2 * np.pi, size=(4, 3))
            fr = rng.uniform(0.6, 5.2, size=(4, 3))
            am = rng.uniform(0.20, 0.36, size=(4, 3))
            def u_exc(t, y, ub, ph=ph, fr=fr, am=am):
                return np.clip(ub + np.sum(am * np.sin(fr * t + ph), axis=1), -cfg.u_max, cfg.u_max)
            tel = simulate_spacecraft(c_k, fault=None, seed=seed + k, u_override_fn=u_exc)
        trajs_X.append(tel["y"].astype(np.float32))
        trajs_U.append(tel["u_cmd"].astype(np.float32))
    return trajs_X, trajs_U


def main() -> None:
    t2_root = init_track2_root()
    runs_dir = anchor.paths.from_root("runs", "nld_iter08_spacecraft_3d_4act")
    runs_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = t2_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pcfg = Spacecraft3DConfig()
    B_rw = build_tetra_rw_matrix(pcfg.rw_gain)

    kcfg_t1 = KoopmanModelConfig(
        state_dim=6, n_actuators=4, lift_dim=14, hidden_dim=80, n_hidden=2,
        state_dependent_g=False, use_quadratic_u=False, rollout_horizon=8,
        batch_size=512, epochs=130, lr=4.5e-3, device=str(device),
    )
    pcfg_t2 = SpectralParallelConfig(
        name="spacecraft_spectral_ps", state_dim=6, n_actuators=4,
        n_complex_pairs=5, n_real_modes=6, hidden_dim=80, n_hidden=2,
        state_dependent_g=False, dB_reg=5e-3, pde_weight=0.04, ortho_weight=0.02,
        rollout_horizon=8, batch_size=512, epochs=130, lr=4.5e-3, device=str(device),
    )

    with ledger.ExperimentManager(runs_dir=runs_dir) as manager:
        run = manager.create_run(pcfg_t2, name="spacecraft_3d_4act_stress", tags=["track2", "nld_iter08", "spacecraft_3d"], auto_snapshot=False)
        log = Logger(
            run_id=run.run_id, module="nld_iter08",
            sinks=[ConsoleSink(min_level=Level.INFO), FileSink(path=run.logs_path(), min_level=Level.DEBUG)],
        )
        run.attach_logger(log)

        log.info(f"Device: {device} | Collecting 24 healthy 6D Spacecraft (d=3, m=4) trajectories...")
        trajs_X, trajs_U = collect_healthy_spacecraft_data(pcfg, n_trajs=24, seed=8000)

        # 1. Train Track 2 PS-NLD Spectral Parallel Space
        log.info("Training Track 2 PS-NLD SpectralParallelSpace (6D, m=4, healthy only)...")
        ps_model = SpectralParallelSpace(pcfg_t2).to(device)
        ps_hist = train_spectral_parallel_space(ps_model, trajs_X, trajs_U, pcfg.dt, pcfg_t2, device=device, stride=3)
        ps_model = ps_model.cpu().eval()
        torch.save(ps_model.state_dict(), ledger.paths.artifacts_dir(run.run_dir) / "spacecraft_spectral_ps.pt")

        # Verify learned B_phys vs exact J^{-1} B_rw!
        tel_ref = simulate_spacecraft(pcfg, fault=None, seed=8099)
        B_true_acc = tel_ref["B_acc"]  # (3, 4)
        w_ps = ps_model.extract_numpy_weights()
        B_ps_phys = w_ps["B0"][3:6, :] * w_ps["x_std"][3:6, None]
        b_err_t2 = float(np.linalg.norm(B_ps_phys - B_true_acc) / np.linalg.norm(B_true_acc))
        log.info(f"  PS-NLD learned B_acc rel err = {b_err_t2*100:.2f}% | real_lambdas={np.round(w_ps['real_lambdas'], 2)} | omegas={np.round(w_ps['omegas'], 2)}")

        # 2. Train Track 1 SCAKD-PF ControlAffineKoopman on IDENTICAL data
        log.info("Training Track 1 SCAKD-PF ControlAffineKoopman (6D, m=4, identical healthy data)...")
        t1_model = ControlAffineKoopman(kcfg_t1).to(device)
        train_koopman_model(t1_model, trajs_X, trajs_U, pcfg.dt, kcfg_t1, device=device, stride=3)
        t1_model = t1_model.cpu().eval()
        torch.save(t1_model.state_dict(), ledger.paths.artifacts_dir(run.run_dir) / "spacecraft_t1_koopman.pt")
        w_t1 = t1_model.extract_numpy_weights()
        B_t1_phys = w_t1["B0"][3:6, :] * w_t1["x_std"][3:6, None]
        b_err_t1 = float(np.linalg.norm(B_t1_phys - B_true_acc) / np.linalg.norm(B_true_acc))
        log.info(f"  Track 1 learned B_acc rel err = {b_err_t1*100:.2f}%")

        # 3. Train Stitched SSM+CUSUM baseline on IDENTICAL data
        log.info("Training Stitched SSM+CUSUM baseline on identical healthy data...")
        ssm_model = train_discrete_ssm(trajs_X, trajs_U, device=device, epochs=60, hidden=72)
        cusum_cfg = calibrate_ssm_cusum(ssm_model.extract_numpy_weights(), tel_ref["y"], tel_ref["u_cmd"], warmup=100, k_sigma=2.2, safety_mult=1.4)
        # Provide learned healthy drift + B_nom from ps_model for Stitched Stage-2 RLS
        B_nom_stitch = np.zeros((6, 4), dtype=np.float64)
        B_nom_stitch[3:6, :] = B_ps_phys
        ps_ctrl_tmp = SpectralParallelController(ps_model, SpectralSyncConfig(), u_max=pcfg.u_max)
        def f_nom_stitch(y_vec):
            z_y, _, _, _ = ps_ctrl_tmp._lift_ops(y_vec, need_ops=False)
            return (w_ps["C_drift"] @ z_y) * w_ps["x_std"]

        # Controller configs for 6D Spacecraft (d=3, m=4)
        scfg_t1 = SyncFlowConfig(
            observer_gain_L=14.0, alpha_min=0.05, pullback_reg=1e-4, use_ams_homotopy=True, ams_homotopy_margin=0.98,
            diag_alpha_threshold=0.82, diag_persist=35, use_proximal_fisher=True,
            pf_omega_d=10.0, pf_omega_dc=2.0, pf_beta_f=0.65, pf_lam_a=0.35, pf_tau_a=0.25,
            pf_cauchy_delta=0.40, pf_prior_anchor=0.012, pf_warmup_s=2.5, pf_transp_thr=0.92,
        )
        scfg_t2 = SpectralSyncConfig(
            observer_gain_L=14.0, omega_d=10.0, omega_dc=2.0, beta_f=0.70, lam_a=0.30,
            tau_a=0.22, cauchy_delta=0.38, prior_anchor=0.012, diag_alpha_threshold=0.84, diag_persist=30,
            warmup_s=2.5, transp_thr=0.92, use_lyapunov_clf=True, clf_gain=0.20, clf_v_thresh=0.25, clf_max_force=0.60,
            use_defect_pullback=True, defect_gain=0.92, defect_ctrl_omega=16.0, defect_always_on=True, defect_max_force=3.5,
            sync_contraction_gain=4.5, sync_lambda_c=2.5, sync_max_force=4.0, actuated_subspace_rpi=True,
        )

        # ---- 4. Full 5-Seed Head-to-Head Across 4 Regimes ----
        N_SEEDS = 5
        methods = ["Blind", "DOB_SMC", "Stitched_RLS", "EKF_Exact", "EKF_Mismatch", "T1_SCAKD_PF", "T2_PS_NLD_v2", "Oracle_RPI"]
        scenarios = [
            ("healthy",    None, 0.0, 15.0, None),
            ("step_dist",  None, 0.65, 22.0, None),
            ("ramp_0.15",  FaultConfig(t_fault=16.0, ramp_time=8.0, degrade_channels=[0], target_alphas=[0.15]), 0.0, 26.0, 0),
            ("dual_wheel", FaultConfig(t_fault=16.0, ramp_time=8.0, degrade_channels=[0, 2], target_alphas=[0.25, 0.40]), 0.0, 26.0, 0),
        ]
        summary = {"b_err_t1_pct": b_err_t1 * 100, "b_err_t2_pct": b_err_t2 * 100, "regimes": {}, "dual_alpha_final": {}, "footprint": {}}

        log.info("\n=== SYSTEM 4: 6D 3D SPACECRAFT (d=3, m=4 PYRAMID RW, 5 SEEDS) ===")
        for sc_name, fc, dist, ps_t, deg_ch in scenarios:
            pr = pcfg.replace(dist_amp=dist, dist_onset=18.0)
            afn, _ = build_alpha_schedule(4, fc)
            summary["regimes"][sc_name] = {}
            for m_name in methods:
                runs = []
                dual_finals = []
                for s in range(N_SEEDS):
                    ctrl = hook = None
                    if m_name == "DOB_SMC": ctrl = GenericDOBSmcController("spacecraft", pr); hook = ctrl.step
                    elif m_name == "Stitched_RLS": ctrl = StitchedSSMRLSRPIController(ssm_model, cusum_cfg, B_nom_stitch, f_nom_stitch, pr.u_max, pr.dt); hook = ctrl.step
                    elif m_name == "EKF_Exact": ctrl = GenericAnalyticalEKFRPI("spacecraft", pr, model_mismatch=False); hook = ctrl.step
                    elif m_name == "EKF_Mismatch": ctrl = GenericAnalyticalEKFRPI("spacecraft", pr, model_mismatch=True); hook = ctrl.step
                    elif m_name == "T1_SCAKD_PF": ctrl = SingularSCAKDController(t1_model, scfg_t1, u_max=pr.u_max); hook = ctrl.step
                    elif m_name == "T2_PS_NLD_v2": ctrl = SpectralParallelController(ps_model, scfg_t2, u_max=pr.u_max); hook = ctrl.step
                    elif m_name == "Oracle_RPI": ctrl = OracleExactRPIController(B_rw, afn, pr.u_max); hook = ctrl.step
                    tel = simulate_spacecraft(pr, fault=fc, seed=28000 + s, control_hook=hook)
                    runs.append(compute_sc_metrics(tel, fc.t_fault if fc else None, ps_t, pr.u_max, ctrl, deg_ch))
                    if sc_name == "dual_wheel" and tel["diag_records"] and "alpha_hat" in tel["diag_records"][-1]:
                        ah = np.array([d["alpha_hat"] for d in tel["diag_records"]])
                        dual_finals.append(ah[-400:].mean(axis=0))
                lats = [r["lat"] for r in runs if r["lat"] is not None]
                isos = [int(r["iso"]) for r in runs if r["iso"] is not None]
                maes = [r["alpha_mae"] for r in runs if r["alpha_mae"] is not None]
                agg = {
                    "rms": float(np.mean([r["rms"] for r in runs])),
                    "rms_std": float(np.std([r["rms"] for r in runs])),
                    "energy": float(np.mean([r["energy"] for r in runs])),
                    "tv": float(np.mean([r["tv"] for r in runs])),
                    "fa": float(np.mean([int(r["fa"]) for r in runs])),
                    "lat": float(np.mean(lats)) if lats else None,
                    "iso": float(np.mean(isos)) if isos else None,
                    "alpha_mae": float(np.mean(maes)) if maes else None,
                }
                summary["regimes"][sc_name][m_name] = agg
                if dual_finals:
                    summary["dual_alpha_final"][m_name] = np.mean(dual_finals, axis=0).tolist()
                lat_s = f"{agg['lat']:5.2f}s" if agg["lat"] is not None else "   n/a"
                iso_s = f"{agg['iso']*100:3.0f}%" if agg["iso"] is not None else " n/a"
                mae_s = f"{agg['alpha_mae']:.3f}" if agg["alpha_mae"] is not None else "  n/a"
                log.info(f"  SC [{sc_name:10s}] {m_name:13s} | RMS={agg['rms']:.4f} | Lat={lat_s} | Iso={iso_s} | MAE={mae_s} | FA={agg['fa']*100:3.0f}% | E={agg['energy']:5.1f} | TV={agg['tv']:6.1f}")

        if summary["dual_alpha_final"]:
            log.info("\n=== DUAL-WHEEL 4-ACTUATOR ISOLATION (True = [0.25, 1.00, 0.40, 1.00]) ===")
            for k_m, v_a in summary["dual_alpha_final"].items():
                log.info(f"  {k_m:13s}: {np.round(v_a, 3)}")

        # CPU Speed & Footprint on 6D (d=3, m=4)
        y0 = np.array([0.1, 0.1, -0.1, 0.2, -0.2, 0.1]); xr0 = np.zeros(6); vb0 = np.array([0.5, -0.3, 0.2]); ub0 = np.array([0.2, -0.1, 0.1, -0.2])
        fp = {
            "T2_PS_NLD_v2": {"params": ps_model.count_parameters(), "kb": ps_model.count_parameters() * 4 / 1024,
                             "us": benchmark_us(SpectralParallelController(ps_model, scfg_t2, pcfg.u_max).step, y0, xr0, vb0, ub0, pcfg.dt)},
            "T1_SCAKD_PF":  {"params": t1_model.count_parameters(), "kb": t1_model.count_parameters() * 4 / 1024,
                             "us": benchmark_us(SingularSCAKDController(t1_model, scfg_t1, pcfg.u_max).step, y0, xr0, vb0, ub0, pcfg.dt)},
            "EKF_Exact":    {"params": 0, "kb": 0.0,
                             "us": benchmark_us(GenericAnalyticalEKFRPI("spacecraft", pcfg, False).step, y0, xr0, vb0, ub0, pcfg.dt)},
        }
        summary["footprint"] = fp
        log.info("\n=== 6D SPACECRAFT (d=3, m=4) CPU SPEED & FOOTPRINT ===")
        for k_f, v_f in fp.items():
            log.info(f"  {k_f:13s}: {v_f['us']:6.1f} us/step | {v_f['params']:6d} params ({v_f['kb']:5.1f} KB)")

        with open(runs_dir / "nld_iter08_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        # ---- Plot Figure 8 (2x2 Master 6D Spacecraft Stress Test) ----
        fig, axs = plt.subplots(2, 2, figsize=(15.5, 10.0))
        ml = ["Blind", "DOB\nSMC", "Stitched\nRLS", "EKF\nExact", "EKF\n25%Err", "Track 1\nSCAKD", "PS-NLD\nv2", "Oracle\nRPI"]
        cols = ["#8c8c8c", "#d62728", "#ff7f0e", "#1f77b4", "#6baed6", "#74c476", "#00441b", "#111111"]
        x8 = np.arange(len(methods))

        # (a) RMS across ramp_0.15 & dual_wheel
        axs[0, 0].bar(x8 - 0.19, [summary["regimes"]["ramp_0.15"][m]["rms"] for m in methods], 0.36, color=cols, alpha=0.80, label="Wheel 1 → 0.15")
        axs[0, 0].bar(x8 + 0.19, [summary["regimes"]["dual_wheel"][m]["rms"] for m in methods], 0.36, color=cols, alpha=0.98, hatch="//", edgecolor="black", lw=0.4, label="Dual [0.25, 1, 0.40, 1]")
        axs[0, 0].set_xticks(x8); axs[0, 0].set_xticklabels(ml, fontsize=8)
        axs[0, 0].set_ylabel("Post-ramp MRP Attitude RMS"); axs[0, 0].set_title("(a) 6D Spacecraft (d=3, m=4): Attitude RMS (5 Seeds)")
        axs[0, 0].legend(fontsize=8); axs[0, 0].grid(True, alpha=0.35, axis="y")

        # (b) False Alarm Rate under Healthy + Step Torque vs Model Mismatch!
        fa_h = [summary["regimes"]["healthy"][m]["fa"] * 100 for m in methods]
        fa_s = [summary["regimes"]["step_dist"][m]["fa"] * 100 for m in methods]
        axs[0, 1].bar(x8 - 0.19, fa_h, 0.36, color="#3182bd", alpha=0.85, label="Healthy FA %")
        axs[0, 1].bar(x8 + 0.19, fa_s, 0.36, color="#e6550d", alpha=0.90, label="3D Step Torque FA %")
        axs[0, 1].set_xticks(x8); axs[0, 1].set_xticklabels(ml, fontsize=8)
        axs[0, 1].set_ylim(0, 115); axs[0, 1].set_ylabel("False Alarm Rate (%)")
        axs[0, 1].set_title("(b) Model-Mismatch & Confounder Stress Test (EKF_25%Err vs Zero-Eq)")
        axs[0, 1].legend(fontsize=8); axs[0, 1].grid(True, alpha=0.35, axis="y")

        # (c) Dual-Wheel 4-Channel Isolation Accuracy (True = [0.25, 1.0, 0.40, 1.0])
        iso_ms = [m for m in ["EKF_Exact", "EKF_Mismatch", "T1_SCAKD_PF", "T2_PS_NLD_v2"] if m in summary["dual_alpha_final"]]
        ch_x = np.arange(4); wb = 0.18
        axs[1, 0].bar(ch_x - 2 * wb, [0.25, 1.0, 0.40, 1.0], wb, color="#111111", label="True α")
        iso_cols = {"EKF_Exact": "#1f77b4", "EKF_Mismatch": "#6baed6", "T1_SCAKD_PF": "#74c476", "T2_PS_NLD_v2": "#00441b"}
        for idx_m, m in enumerate(iso_ms):
            axs[1, 0].bar(ch_x + (idx_m - 1) * wb, summary["dual_alpha_final"][m], wb, color=iso_cols[m], label=m)
        axs[1, 0].set_xticks(ch_x); axs[1, 0].set_xticklabels(["RW 1\n(0.25)", "RW 2\n(1.00)", "RW 3\n(0.40)", "RW 4\n(1.00)"])
        axs[1, 0].set_ylim(0, 1.18); axs[1, 0].set_ylabel(r"Estimated $\hat{\alpha}_i$")
        axs[1, 0].set_title("(c) Simultaneous 2-of-4 Reaction-Wheel Isolation in 3D")
        axs[1, 0].legend(fontsize=7.8, loc="lower right"); axs[1, 0].grid(True, alpha=0.35, axis="y")

        # (d) Pareto: RMS vs Control Chattering TV & CPU Latency
        for m, lbl, col in zip(methods[1:], ["DOB-SMC", "Stitched", "EKF-Exact", "EKF-25%Err", "Track 1", "PS-NLD v2", "Oracle"], cols[1:]):
            d = summary["regimes"]["ramp_0.15"][m]
            sz = 220 if m == "T2_PS_NLD_v2" else 100
            mk = "*" if m == "T2_PS_NLD_v2" else "o"
            axs[1, 1].scatter(d["tv"], d["rms"], s=sz, color=col, marker=mk, edgecolor="black", lw=0.8, zorder=5)
            dx = -160 if m == "DOB_SMC" else 22
            axs[1, 1].text(d["tv"] + dx, d["rms"] * 1.04, f"{lbl}\n(E={d['energy']:.1f})", fontsize=7.5, fontweight=("bold" if m == "T2_PS_NLD_v2" else "normal"), color=col)
        axs[1, 1].set_xlabel(r"Control Chattering TV($u$) — Lower is Smoother")
        axs[1, 1].set_ylabel("Post-ramp Attitude RMS (Wheel 1 → 0.15)")
        axs[1, 1].set_title(f"(d) Pareto & CPU: PS-NLD v2 ({fp['T2_PS_NLD_v2']['us']:.0f}µs) vs EKF ({fp['EKF_Exact']['us']:.0f}µs)")
        axs[1, 1].grid(True, alpha=0.35)

        fig.suptitle("Track 2 (Iter 8): System 4 — 6D Rigid-Body Spacecraft Attitude (d=3, m=4 Pyramid Reaction Wheels)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(ledger.paths.artifacts_dir(run.run_dir) / "nld_iter08_spacecraft_3d_4act.png", dpi=200)
        fig.savefig(fig_dir / "nld_iter08_spacecraft_3d_4act.png", dpi=200)
        plt.close(fig)

        run.mark_complete()
        log.close()
        print("Track 2 Iteration 8 complete!")


if __name__ == "__main__":
    main()
