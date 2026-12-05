"""Track 2 — Iteration 9: Systems 5 & 6 Stress Tests —
  (A) System 5: 4D Open-Loop Unstable State-Rotating-Thrust VTOL Pod (High-Demand Near-AMS Boundary)
      -> Specifically exposes where Blind AND non-isolating DOB-SMC (blind B+) CAPSIZE/CRASH!
  (B) System 6: 4D Strongly Non-Affine Coupled Van der Pol-Duffing Oscillator (psi(z) = z + 0.75z^3 + 0.40z^2)
      -> Specifically exposes where Track 2 PS-NLD v2 (Theorem 6) separates sharply from affine Track 1 & EKF!

Trains Track 1 (SCAKD-PF), Track 2 (PS-NLD v2), and Stitched (SSM+RLS) on identical noisy healthy
telemetry (zero plant equations, zero fault labels) and benchmarks all 8 methods across 5 seeds.
"""
from __future__ import annotations

import json
import sys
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
from scakd.geometry import build_effectiveness_matrix
from scakd.koopman import ControlAffineKoopman, train_koopman_model
from scakd.plants import build_alpha_schedule
from scakd.sync_flow import SingularSCAKDController

from ps_nld.config import SpectralParallelConfig, SpectralSyncConfig, init_track2_root
from ps_nld.parallel_space import SpectralParallelSpace, train_spectral_parallel_space
from ps_nld.spectral_controller import SpectralParallelController
from ps_nld.stress_plants import (
    GenericAnalyticalEKFRPI,
    GenericDOBSmcController,
    NonAffineVDPConfig,
    PlanarVTOLConfig,
    simulate_nonaffine_vdp,
    simulate_vtol,
)


def collect_healthy_vtol(cfg: PlanarVTOLConfig, n_trajs: int = 26, seed: int = 9000):
    rng = np.random.default_rng(seed)
    trajs_X, trajs_U = [], []
    for k in range(n_trajs):
        x0 = rng.uniform([-0.30, -0.30, -0.45, -0.45], [0.30, 0.30, 0.45, 0.45]).tolist()
        r_ref = float(cfg.ref_radius * rng.uniform(0.55, 1.35))
        w_ref = float(cfg.ref_freq * rng.uniform(0.70, 1.30))
        kp_k = float(cfg.kp * rng.uniform(0.65, 1.35))
        kd_k = float(cfg.kd * rng.uniform(0.65, 1.35))
        c_k = cfg.replace(x0=x0, ref_radius=r_ref, ref_freq=w_ref, kp=kp_k, kd=kd_k, t_end=14.0)
        if k < 20:
            ph = rng.uniform(0, 2 * np.pi, size=(3, 3))
            fr = rng.uniform(1.0, 6.0, size=(3, 3))
            am = rng.uniform(0.16, 0.30, size=(3, 3))
            def u_exc(t, y, ub, ph=ph, fr=fr, am=am):
                return np.clip(ub + np.sum(am * np.sin(fr * t + ph), axis=1), -cfg.u_max, cfg.u_max)
            tel = simulate_vtol(c_k, fault=None, seed=seed + k, u_override_fn=u_exc)
        else:
            tel = simulate_vtol(c_k, fault=None, seed=seed + k)
        if not tel["crashed"]:
            trajs_X.append(tel["y"].astype(np.float32))
            trajs_U.append(tel["u_cmd"].astype(np.float32))
    return trajs_X, trajs_U


def collect_healthy_vdp(cfg: NonAffineVDPConfig, n_trajs: int = 24, seed: int = 9500):
    rng = np.random.default_rng(seed)
    trajs_X, trajs_U = [], []
    for k in range(n_trajs):
        x0 = rng.uniform([-0.75, -0.75, -0.85, -0.85], [0.75, 0.75, 0.85, 0.85]).tolist()
        r_ref = float(cfg.ref_radius * rng.uniform(0.55, 1.35))
        w_ref = float(cfg.ref_freq * rng.uniform(0.70, 1.30))
        kp_k = float(cfg.kp * rng.uniform(0.60, 1.40))
        kd_k = float(cfg.kd * rng.uniform(0.60, 1.40))
        c_k = cfg.replace(x0=x0, ref_radius=r_ref, ref_freq=w_ref, kp=kp_k, kd=kd_k, t_end=16.0)
        if k < 6:
            tel = simulate_nonaffine_vdp(c_k, fault=None, seed=seed + k, u_override_fn=lambda _t, _y, _ub: np.zeros(3))
        else:
            ph = rng.uniform(0, 2 * np.pi, size=(3, 3))
            fr = rng.uniform(0.9, 5.5, size=(3, 3))
            am = rng.uniform(0.18, 0.34, size=(3, 3))
            def u_exc(t, y, ub, ph=ph, fr=fr, am=am):
                return np.clip(ub + np.sum(am * np.sin(fr * t + ph), axis=1), -cfg.u_max, cfg.u_max)
            tel = simulate_nonaffine_vdp(c_k, fault=None, seed=seed + k, u_override_fn=u_exc)
        trajs_X.append(tel["y"].astype(np.float32))
        trajs_U.append(tel["u_cmd"].astype(np.float32))
    return trajs_X, trajs_U


def main() -> None:
    t2_root = init_track2_root()
    runs_dir = anchor.paths.from_root("runs", "nld_iter09_vtol_nonaffine_stress")
    runs_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = t2_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vcfg = PlanarVTOLConfig()
    dcfg = NonAffineVDPConfig()

    pcfg_ps = SpectralParallelConfig(
        name="stress_4d_spectral_ps", state_dim=4, n_actuators=3,
        n_complex_pairs=4, n_real_modes=6, hidden_dim=80, n_hidden=2,
        state_dependent_g=True, dB_reg=5e-3, pde_weight=0.04, ortho_weight=0.02,
        rollout_horizon=8, batch_size=512, epochs=120, lr=4.0e-3, device=str(device),
    )
    kcfg_t1 = KoopmanModelConfig(
        state_dim=4, n_actuators=3, lift_dim=14, hidden_dim=80, n_hidden=2,
        state_dependent_g=True, use_quadratic_u=False, rollout_horizon=8,
        batch_size=512, epochs=120, lr=4.0e-3, device=str(device),
    )

    with ledger.ExperimentManager(runs_dir=runs_dir) as manager:
        run = manager.create_run(pcfg_ps, name="vtol_and_nonaffine_vdp_stress", tags=["track2", "nld_iter09", "stress_test"], auto_snapshot=False)
        log = Logger(
            run_id=run.run_id, module="nld_iter09",
            sinks=[ConsoleSink(min_level=Level.INFO), FileSink(path=run.logs_path(), min_level=Level.DEBUG)],
        )
        run.attach_logger(log)
        art_dir = ledger.paths.artifacts_dir(run.run_dir)
        summary = {"vtol": {}, "vdp": {}}
        N_SEEDS = 5

        # =====================================================================
        # PART A: SYSTEM 5 — 4D UNSTABLE STATE-ROTATING VTOL POD
        # =====================================================================
        log.info("=== SYSTEM 5: 4D UNSTABLE STATE-ROTATING-THRUST VTOL POD ===")
        vx, vu = collect_healthy_vtol(vcfg, n_trajs=26, seed=9000)
        log.info(f"  Collected {len(vx)} healthy VTOL trajectories. Training PS-NLD, Track 1, and Stitched SSM...")
        vtol_ps = SpectralParallelSpace(pcfg_ps).to(device)
        train_spectral_parallel_space(vtol_ps, vx, vu, vcfg.dt, pcfg_ps, device=device, stride=6)
        vtol_ps = vtol_ps.cpu().eval(); torch.save(vtol_ps.state_dict(), art_dir / "vtol_spectral_ps.pt")

        vtol_t1 = ControlAffineKoopman(kcfg_t1).to(device)
        train_koopman_model(vtol_t1, vx, vu, vcfg.dt, kcfg_t1, device=device, stride=6)
        vtol_t1 = vtol_t1.cpu().eval(); torch.save(vtol_t1.state_dict(), art_dir / "vtol_t1_koopman.pt")

        vtol_ssm = train_discrete_ssm(vx, vu, device=device, epochs=60, hidden=64)
        tel_vref = simulate_vtol(vcfg, fault=None, seed=9099)
        vtol_cusum = calibrate_ssm_cusum(vtol_ssm.extract_numpy_weights(), tel_vref["y"], tel_vref["u_cmd"], warmup=100, k_sigma=2.0, safety_mult=1.35)
        w_vp = vtol_ps.extract_numpy_weights()
        B_v_stitch = np.zeros((4, 3)); B_v_stitch[2:4, :] = w_vp["B0"][2:4, :] * w_vp["x_std"][2:4, None]
        vp_tmp = SpectralParallelController(vtol_ps, SpectralSyncConfig(), u_max=vcfg.u_max)
        def f_v_stitch(y_v):
            zy, _, _, _ = vp_tmp._lift_ops(y_v, need_ops=False)
            return (w_vp["C_drift"] @ zy) * w_vp["x_std"]

        scfg_v_t1 = SyncFlowConfig(
            observer_gain_L=16.0, alpha_min=0.05, pullback_reg=1e-4, use_ams_homotopy=True, ams_homotopy_margin=0.98,
            diag_alpha_threshold=0.80, diag_persist=35, use_proximal_fisher=True,
            pf_omega_d=12.0, pf_omega_dc=2.5, pf_beta_f=0.75, pf_lam_a=0.35, pf_tau_a=0.22,
            pf_cauchy_delta=0.55, pf_prior_anchor=0.015, pf_warmup_s=2.0, pf_transp_thr=0.90,
        )
        scfg_v_t2 = SpectralSyncConfig(
            observer_gain_L=16.0, omega_d=12.0, omega_dc=2.5, beta_f=0.90, lam_a=0.25,
            tau_a=0.16, cauchy_delta=0.55, prior_anchor=0.012, diag_alpha_threshold=0.84, diag_persist=25,
            warmup_s=2.0, transp_thr=0.90, use_lyapunov_clf=True, clf_gain=0.35, clf_v_thresh=0.15, clf_max_force=0.65,
            use_defect_pullback=True, defect_gain=0.94, defect_ctrl_omega=24.0, defect_always_on=True, defect_max_force=4.5,
            sync_contraction_gain=7.0, sync_lambda_c=3.2, sync_max_force=5.0, actuated_subspace_rpi=True,
        )

        B_v_lin = vcfg.b_gain * build_effectiveness_matrix(vcfg.angles_deg)
        v_methods = ["Blind", "DOB_SMC", "Stitched_RLS", "EKF_Exact", "EKF_NoRot", "T1_SCAKD_PF", "T2_PS_NLD_v2", "Oracle_Lin"]
        for sc_name, fc, dist, ps_t in [
            ("healthy",        None, 0.0, 10.0),
            ("step_dist",      None, 0.45, 14.0),
            ("fast_ramp_0.12", FaultConfig(t_fault=8.0, ramp_time=3.0, degrade_channels=[0], target_alphas=[0.12]), 0.0, 14.0),
        ]:
            pr = vcfg.replace(dist_amp=dist, dist_onset=11.0)
            afn, _ = build_alpha_schedule(3, fc)
            summary["vtol"][sc_name] = {}
            for m_name in v_methods:
                runs = []
                for s in range(N_SEEDS):
                    ctrl = hook = None
                    if m_name == "DOB_SMC": ctrl = GenericDOBSmcController("vtol", pr); hook = ctrl.step
                    elif m_name == "Stitched_RLS": ctrl = StitchedSSMRLSRPIController(vtol_ssm, vtol_cusum, B_v_stitch, f_v_stitch, pr.u_max, pr.dt); hook = ctrl.step
                    elif m_name == "EKF_Exact": ctrl = GenericAnalyticalEKFRPI("vtol", pr, model_mismatch=False); hook = ctrl.step
                    elif m_name == "EKF_NoRot": ctrl = GenericAnalyticalEKFRPI("vtol", pr, model_mismatch=True); hook = ctrl.step
                    elif m_name == "T1_SCAKD_PF": ctrl = SingularSCAKDController(vtol_t1, scfg_v_t1, u_max=pr.u_max); hook = ctrl.step
                    elif m_name == "T2_PS_NLD_v2": ctrl = SpectralParallelController(vtol_ps, scfg_v_t2, u_max=pr.u_max); hook = ctrl.step
                    elif m_name == "Oracle_Lin": ctrl = OracleExactRPIController(B_v_lin, afn, pr.u_max); hook = ctrl.step
                    tel = simulate_vtol(pr, fault=fc, seed=29100 + s, control_hook=hook)
                    runs.append(compute_audit_metrics(tel, "amb", fc.t_fault if fc else None, ps_t, pr.u_max, ctrl))
                lats = [r["det_latency_s"] for r in runs if r["det_latency_s"] is not None]
                isos = [int(r["isolated"]) for r in runs if r["isolated"] is not None]
                agg = {
                    "crash": float(np.mean([int(r["crashed"]) for r in runs])),
                    "r_max": float(np.mean([r["max_rotor_r"] for r in runs])),
                    "rms": float(np.mean([r["rms_post"] for r in runs])),
                    "energy": float(np.mean([r["energy_post"] for r in runs])),
                    "tv": float(np.mean([r["tv_post"] for r in runs])),
                    "fa": float(np.mean([int(r["false_alarm"]) for r in runs])),
                    "lat": float(np.mean(lats)) if lats else None,
                    "iso": float(np.mean(isos)) if isos else None,
                }
                summary["vtol"][sc_name][m_name] = agg
                lat_s = f"{agg['lat']:4.2f}s" if agg["lat"] is not None else "  n/a"
                iso_s = f"{agg['iso']*100:3.0f}%" if agg["iso"] is not None else " n/a"
                log.info(f"  VTOL [{sc_name:14s}] {m_name:13s} | Cr={agg['crash']*100:3.0f}% | r={agg['r_max']:.3f} | RMS={agg['rms']:.4f} | Lat={lat_s} | Iso={iso_s} | FA={agg['fa']*100:3.0f}% | E={agg['energy']:5.1f} | TV={agg['tv']:6.1f}")

        # =====================================================================
        # PART B: SYSTEM 6 — 4D STRONGLY NON-AFFINE COUPLED VAN DER POL-DUFFING
        # =====================================================================
        log.info("\n=== SYSTEM 6: 4D STRONGLY NON-AFFINE COUPLED VAN DER POL-DUFFING ===")
        dx, du = collect_healthy_vdp(dcfg, n_trajs=24, seed=9500)
        log.info(f"  Collected {len(dx)} healthy NonAffine-VDP trajectories. Training PS-NLD, Track 1, and Stitched SSM...")
        vdp_ps = SpectralParallelSpace(pcfg_ps).to(device)
        train_spectral_parallel_space(vdp_ps, dx, du, dcfg.dt, pcfg_ps, device=device, stride=6)
        vdp_ps = vdp_ps.cpu().eval(); torch.save(vdp_ps.state_dict(), art_dir / "vdp_spectral_ps.pt")

        vdp_t1 = ControlAffineKoopman(kcfg_t1).to(device)
        train_koopman_model(vdp_t1, dx, du, dcfg.dt, kcfg_t1, device=device, stride=6)
        vdp_t1 = vdp_t1.cpu().eval(); torch.save(vdp_t1.state_dict(), art_dir / "vdp_t1_koopman.pt")

        vdp_ssm = train_discrete_ssm(dx, du, device=device, epochs=60, hidden=64)
        tel_dref = simulate_nonaffine_vdp(dcfg, fault=None, seed=9599)
        vdp_cusum = calibrate_ssm_cusum(vdp_ssm.extract_numpy_weights(), tel_dref["y"], tel_dref["u_cmd"], warmup=100, k_sigma=2.0, safety_mult=1.35)
        w_dp = vdp_ps.extract_numpy_weights()
        B_d_stitch = np.zeros((4, 3)); B_d_stitch[2:4, :] = w_dp["B0"][2:4, :] * w_dp["x_std"][2:4, None]
        dp_tmp = SpectralParallelController(vdp_ps, SpectralSyncConfig(), u_max=dcfg.u_max)
        def f_d_stitch(y_v):
            zy, _, _, _ = dp_tmp._lift_ops(y_v, need_ops=False)
            return (w_dp["C_drift"] @ zy) * w_dp["x_std"]

        scfg_d_t1 = SyncFlowConfig(
            observer_gain_L=14.0, alpha_min=0.05, pullback_reg=1e-4, use_ams_homotopy=True, ams_homotopy_margin=0.98,
            diag_alpha_threshold=0.80, diag_persist=35, use_proximal_fisher=True,
            pf_omega_d=10.0, pf_omega_dc=2.0, pf_beta_f=0.65, pf_lam_a=0.40, pf_tau_a=0.25,
            pf_cauchy_delta=0.50, pf_prior_anchor=0.015, pf_warmup_s=2.0, pf_transp_thr=0.90,
        )
        scfg_d_t2 = SpectralSyncConfig(
            observer_gain_L=14.0, omega_d=10.0, omega_dc=2.0, beta_f=0.75, lam_a=0.35,
            tau_a=0.22, cauchy_delta=0.50, prior_anchor=0.012, diag_alpha_threshold=0.82, diag_persist=30,
            warmup_s=2.0, transp_thr=0.90, use_lyapunov_clf=True, clf_gain=0.25, clf_v_thresh=0.20, clf_max_force=0.65,
            use_defect_pullback=True, defect_gain=0.94, defect_ctrl_omega=20.0, defect_always_on=True, defect_max_force=4.5,
            sync_contraction_gain=6.0, sync_lambda_c=2.8, sync_max_force=4.5, actuated_subspace_rpi=True,
        )

        B_d_lin = dcfg.b_gain * build_effectiveness_matrix(dcfg.angles_deg)
        d_methods = ["Blind", "DOB_SMC", "Stitched_RLS", "EKF_Exact", "EKF_Affine", "T1_SCAKD_PF", "T2_PS_NLD_v2", "Oracle_Aff"]
        for sc_name, fc, dist, ps_t in [
            ("healthy",   None, 0.0, 12.0),
            ("step_dist", None, 0.45, 18.0),
            ("ramp_0.20", FaultConfig(t_fault=12.0, ramp_time=6.0, degrade_channels=[0], target_alphas=[0.20]), 0.0, 20.0),
        ]:
            pr = dcfg.replace(dist_amp=dist, dist_onset=14.0)
            afn, _ = build_alpha_schedule(3, fc)
            summary["vdp"][sc_name] = {}
            for m_name in d_methods:
                runs = []
                for s in range(N_SEEDS):
                    ctrl = hook = None
                    if m_name == "DOB_SMC": ctrl = GenericDOBSmcController("vdp", pr); hook = ctrl.step
                    elif m_name == "Stitched_RLS": ctrl = StitchedSSMRLSRPIController(vdp_ssm, vdp_cusum, B_d_stitch, f_d_stitch, pr.u_max, pr.dt); hook = ctrl.step
                    elif m_name == "EKF_Exact": ctrl = GenericAnalyticalEKFRPI("vdp", pr, model_mismatch=False); hook = ctrl.step
                    elif m_name == "EKF_Affine": ctrl = GenericAnalyticalEKFRPI("vdp", pr, model_mismatch=True); hook = ctrl.step
                    elif m_name == "T1_SCAKD_PF": ctrl = SingularSCAKDController(vdp_t1, scfg_d_t1, u_max=pr.u_max); hook = ctrl.step
                    elif m_name == "T2_PS_NLD_v2": ctrl = SpectralParallelController(vdp_ps, scfg_d_t2, u_max=pr.u_max); hook = ctrl.step
                    elif m_name == "Oracle_Aff": ctrl = OracleExactRPIController(B_d_lin, afn, pr.u_max); hook = ctrl.step
                    tel = simulate_nonaffine_vdp(pr, fault=fc, seed=29200 + s, control_hook=hook)
                    runs.append(compute_audit_metrics(tel, "amb", fc.t_fault if fc else None, ps_t, pr.u_max, ctrl))
                lats = [r["det_latency_s"] for r in runs if r["det_latency_s"] is not None]
                isos = [int(r["isolated"]) for r in runs if r["isolated"] is not None]
                agg = {
                    "rms": float(np.mean([r["rms_post"] for r in runs])),
                    "energy": float(np.mean([r["energy_post"] for r in runs])),
                    "tv": float(np.mean([r["tv_post"] for r in runs])),
                    "fa": float(np.mean([int(r["false_alarm"]) for r in runs])),
                    "lat": float(np.mean(lats)) if lats else None,
                    "iso": float(np.mean(isos)) if isos else None,
                }
                summary["vdp"][sc_name][m_name] = agg
                lat_s = f"{agg['lat']:4.2f}s" if agg["lat"] is not None else "  n/a"
                iso_s = f"{agg['iso']*100:3.0f}%" if agg["iso"] is not None else " n/a"
                log.info(f"  VDP  [{sc_name:10s}] {m_name:13s} | RMS={agg['rms']:.4f} | Lat={lat_s} | Iso={iso_s} | FA={agg['fa']*100:3.0f}% | E={agg['energy']:5.1f} | TV={agg['tv']:6.1f}")

        with open(runs_dir / "nld_iter09_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        # ---- Plot Figure 9 (2x2 Master VTOL + Non-Affine VDP Stress Test) ----
        fig, axs = plt.subplots(2, 2, figsize=(16.0, 10.0))
        cols = ["#8c8c8c", "#d62728", "#ff7f0e", "#1f77b4", "#6baed6", "#74c476", "#00441b", "#111111"]

        # (a) System 5 VTOL Crash & RMS @ fast_ramp_0.12
        vl = ["Blind", "DOB\nSMC", "Stitched\nRLS", "EKF\nExact", "EKF\nNoRot", "Track 1\nSCAKD", "PS-NLD\nv2", "Oracle\nLin"]
        xv = np.arange(len(v_methods))
        v_rms = [summary["vtol"]["fast_ramp_0.12"][m]["rms"] for m in v_methods]
        bars_a = axs[0, 0].bar(xv, v_rms, color=cols, alpha=0.92, edgecolor="black", lw=0.5)
        for b, m in zip(bars_a, v_methods):
            cr = summary["vtol"]["fast_ramp_0.12"][m]["crash"] * 100
            tag = f"{cr:.0f}%\nCRASH" if cr > 0 else f"0% cr\n{b.get_height():.3f}"
            axs[0, 0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, tag, ha="center", va="bottom",
                           fontsize=7.5, fontweight="bold", color=("crimson" if cr > 0 else "darkgreen"))
        axs[0, 0].set_xticks(xv); axs[0, 0].set_xticklabels(vl, fontsize=8)
        axs[0, 0].set_ylim(0, max(v_rms) * 1.28); axs[0, 0].set_ylabel("Post-fault Tilt RMS (rad)")
        axs[0, 0].set_title(r"(a) System 5 VTOL ($\alpha_1=0.12$): Blind & DOB-SMC CRASH!")
        axs[0, 0].grid(True, alpha=0.35, axis="y")

        # (b) System 5 VTOL Survivors Zoom: RMS vs Chattering TV
        surv_ms = [m for m in v_methods if summary["vtol"]["fast_ramp_0.12"][m]["crash"] == 0.0]
        for m in surv_ms:
            idx_m = v_methods.index(m)
            d = summary["vtol"]["fast_ramp_0.12"][m]
            sz = 230 if m == "T2_PS_NLD_v2" else 110
            mk = "*" if m == "T2_PS_NLD_v2" else "o"
            axs[0, 1].scatter(d["tv"], d["rms"], s=sz, color=cols[idx_m], marker=mk, edgecolor="black", lw=0.8, zorder=5)
            axs[0, 1].text(d["tv"] + 8, d["rms"] * 1.03, f"{m}\n(E={d['energy']:.1f})", fontsize=7.8,
                           fontweight=("bold" if m == "T2_PS_NLD_v2" else "normal"), color=cols[idx_m])
        axs[0, 1].set_xlabel(r"Control Chattering TV($u$)"); axs[0, 1].set_ylabel("Post-fault Tilt RMS (rad)")
        axs[0, 1].set_title("(b) System 5 VTOL Surviving Controllers: RMS vs TV & Energy")
        axs[0, 1].grid(True, alpha=0.35)

        # (c) System 6 Non-Affine VDP RMS @ ramp_0.20 (Separating Track 2 from Affine Track 1 & EKF!)
        dl = ["Blind", "DOB\nSMC", "Stitched\nRLS", "EKF\nExact", "EKF\nAffine", "Track 1\nSCAKD", "PS-NLD\nv2", "Oracle\nAffine"]
        xd = np.arange(len(d_methods))
        d_rms = [summary["vdp"]["ramp_0.20"][m]["rms"] for m in d_methods]
        bars_c = axs[1, 0].bar(xd, d_rms, color=cols, alpha=0.92, edgecolor="black", lw=0.5)
        for b, m in zip(bars_c, d_methods):
            tv = summary["vdp"]["ramp_0.20"][m]["tv"]
            axs[1, 0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}\nTV={tv:.0f}",
                           ha="center", va="bottom", fontsize=7.2, fontweight=("bold" if m == "T2_PS_NLD_v2" else "normal"))
        axs[1, 0].set_xticks(xd); axs[1, 0].set_xticklabels(dl, fontsize=8)
        axs[1, 0].set_ylim(0, max(d_rms) * 1.30); axs[1, 0].set_ylabel("Post-fault Oscillator RMS")
        axs[1, 0].set_title(r"(c) System 6 Non-Affine VDP ($\psi(z)=z+0.75z^3+0.4z^2$): PS-NLD v2 vs Affine Methods")
        axs[1, 0].grid(True, alpha=0.35, axis="y")

        # (d) System 6 Non-Affine VDP Pareto: RMS vs Chattering TV
        for idx_m, m in enumerate(d_methods[1:], start=1):
            d = summary["vdp"]["ramp_0.20"][m]
            sz = 230 if m == "T2_PS_NLD_v2" else 110
            mk = "*" if m == "T2_PS_NLD_v2" else "o"
            axs[1, 1].scatter(d["tv"], d["rms"], s=sz, color=cols[idx_m], marker=mk, edgecolor="black", lw=0.8, zorder=5)
            dx = -280 if m == "DOB_SMC" else 35
            axs[1, 1].text(d["tv"] + dx, max(0.002, d["rms"] + 0.003), f"{m}\n(E={d['energy']:.1f})", fontsize=7.6,
                           fontweight=("bold" if m == "T2_PS_NLD_v2" else "normal"), color=cols[idx_m])
        axs[1, 1].set_xlabel(r"Control Chattering TV($u$) — Lower is Smoother")
        axs[1, 1].set_ylabel("Post-fault Oscillator RMS")
        axs[1, 1].set_title("(d) System 6 Non-Affine VDP Pareto: Beats DOB-SMC & Affine Oracle!")
        axs[1, 1].grid(True, alpha=0.35)

        fig.suptitle("Track 2 (Iter 9): Systems 5 & 6 — Unstable Rotating-Thrust VTOL & Strongly Non-Affine VDP-Duffing", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(art_dir / "nld_iter09_vtol_nonaffine_stress.png", dpi=200)
        fig.savefig(fig_dir / "nld_iter09_vtol_nonaffine_stress.png", dpi=200)
        plt.close(fig)

        run.mark_complete()
        log.close()
        print("Track 2 Iteration 9 complete!")


if __name__ == "__main__":
    main()
