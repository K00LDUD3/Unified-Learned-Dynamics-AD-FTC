"""R&D Iteration 3: Confounder Separation, Multi-Actuator Isolation & Infeasible-Fault Stress Tests.

Directly tests Proposal Section 6.2 (Confounders) and Section 6.7 (Physical Feasibility Limits):
  Scenario 1 (Pure External Step Disturbance, NO fault):
      Tests whether SCAKD's (alpha_hat, w_hat) decomposition rejects external load shifts
      without false alarms, while naive tracking_error / model_residual / SSM false-alarm.
  Scenario 2 (Simultaneous External Disturbance + Actuator 1 Degradation):
      Step disturbance at t=12s followed by actuator 1 degradation ramp at t=28s.
  Scenario 3 (Harmonic Unmodeled Disturbance, NO fault):
      Oscillatory external perturbation at incommensurate frequency omega_d = 1.73 rad/s.
  Scenario 4 (Dual-Actuator Simultaneous Degradation):
      Actuator 0 -> 0.45 AND Actuator 1 -> 0.60 simultaneously; tests simultaneous isolation.
  Scenario 5 (Physically Infeasible Severe Degradation, alpha_0 -> 0.10 at high demand 0.78):
      Compares Blind vs SCAKD (no homotopy) vs SCAKD (with AMS homotopy).
  Scenario 6 (Ablation: SCAKD WITHOUT disturbance observer w_hat on Scenario 1):
      Proves why explicit multiplicative/additive NLD separation matters.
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
from scakd.koopman import ControlAffineKoopman, train_koopman_model
from scakd.plants import simulate_hopf
from scakd.sync_flow import SingularSCAKDController
from iter02_scakd_hopf import (
    first_crossing,
    generate_healthy_training_data,
    oracle_residual_signal,
    rolling_mean,
    ssm_score,
    train_baseline_ssm,
)


def main() -> None:
    root = init_project_root()
    runs_dir = anchor.paths.from_root("runs", "iter03_confounders_stress")
    runs_dir.mkdir(parents=True, exist_ok=True)

    cfg = ExperimentConfig(
        name="iter03_confounders_stress",
        seed=42,
        plant=HopfPlantConfig(
            demand_fraction_of_healthy_ams=0.65,
            kp=4.0,
            ki=2.5,
            meas_noise_std=0.015,
            proc_noise_std=0.005,
            t_end=65.0,
        ),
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
            epochs=100,
            lr=2e-3,
            spectral_reg=1e-3,
            device="cuda",
        ),
        sync=SyncFlowConfig(
            observer_gain_L=10.0,
            gamma_alpha=2.2,
            gamma_w=14.0,
            sigma_w=0.01,
            alpha_min=0.05,
            use_disturbance_observer=True,
            use_ams_homotopy=True,
            ams_homotopy_margin=0.98,
            diag_alpha_threshold=0.88,
            diag_persist=20,
        ),
    )
    validate_or_raise(cfg)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if (cfg.model.device == "cuda" and torch.cuda.is_available()) else "cpu")

    # Load trained weights from iter02 if available, otherwise train fresh
    iter02_weights = sorted(root.glob("runs/iter02_scakd_hopf/0000_train_models/*/artifacts/koopman.pt"))
    koopman = ControlAffineKoopman(cfg.model).to(device)
    if iter02_weights:
        koopman.load_state_dict(torch.load(iter02_weights[-1], map_location=device, weights_only=True))
        koopman.eval()
        ssm_w = iter02_weights[-1].parent / "baseline_ssm.pt"
        from iter02_scakd_hopf import BaselineSSM
        base_ssm = BaselineSSM(state_dim=2, input_dim=3).to(device)
        base_ssm.load_state_dict(torch.load(ssm_w, map_location=device, weights_only=True))
        base_ssm.eval()
    else:
        trajs_X, trajs_U = generate_healthy_training_data(cfg)
        train_koopman_model(koopman, trajs_X, trajs_U, cfg.plant.dt, cfg.model, device)
        base_ssm = train_baseline_ssm(trajs_X, trajs_U, device, epochs=60)

    # Calibrate baseline thresholds on healthy run
    tel_cal = simulate_hopf(cfg.plant, fault=None, seed=cfg.seed + 500)
    settle_idx = int(np.searchsorted(tel_cal["t"], 10.0))
    thr_track = float(rolling_mean(np.linalg.norm(tel_cal["y"] - tel_cal["x_ref"], axis=1), 50)[settle_idx:].mean()
                      + 4.0 * rolling_mean(np.linalg.norm(tel_cal["y"] - tel_cal["x_ref"], axis=1), 50)[settle_idx:].std())
    thr_res = float(oracle_residual_signal(tel_cal, cfg.plant)[settle_idx:].mean()
                    + 4.0 * oracle_residual_signal(tel_cal, cfg.plant)[settle_idx:].std())
    s_ssm_cal = rolling_mean(ssm_score(base_ssm, tel_cal["y"], tel_cal["u_base"], device), 40)
    thr_ssm = float(s_ssm_cal[settle_idx:].mean() + 4.0 * s_ssm_cal[settle_idx:].std())

    with ledger.ExperimentManager(runs_dir=runs_dir) as manager:
        run = manager.create_run(cfg, name="iter03_stress_suite", tags=["iter03", "confounders", "stress"], auto_snapshot=False)
        log = Logger(
            run_id=run.run_id,
            module="iter03",
            sinks=[
                ConsoleSink(min_level=Level.INFO),
                FileSink(path=run.logs_path(), min_level=Level.DEBUG),
                FileSink(path=run.metrics_path(), min_level=Level.INFO),
            ],
        )
        run.attach_logger(log)

        results = {}

        # --- Scenario 1: Pure Step External Disturbance (NO fault!) ---
        p_s1 = cfg.plant.replace(dist_amp=0.35, dist_freq=0.0, dist_onset=15.0)
        tel_s1_b = simulate_hopf(p_s1, fault=None, seed=2001)
        sc_s1 = SingularSCAKDController(koopman, cfg.sync, u_max=p_s1.u_max, enable_correction=True)
        tel_s1_s = simulate_hopf(p_s1, fault=None, seed=2001, control_hook=sc_s1.step)
        ah_s1 = np.array([d["alpha_hat"] for d in tel_s1_s["diag_records"]])
        wh_s1 = np.array([d["w_hat"] for d in tel_s1_s["diag_records"]])

        # Ablation: SCAKD WITHOUT w_hat on Scenario 1
        sc_s1_now = SingularSCAKDController(
            koopman, cfg.sync.replace(use_disturbance_observer=False), u_max=p_s1.u_max, enable_correction=True
        )
        tel_s1_now = simulate_hopf(p_s1, fault=None, seed=2001, control_hook=sc_s1_now.step)
        ah_s1_now = np.array([d["alpha_hat"] for d in tel_s1_now["diag_records"]])

        fa_track_s1 = first_crossing(rolling_mean(np.linalg.norm(tel_s1_b["y"] - tel_s1_b["x_ref"], axis=1), 50), thr_track, settle_idx, 10) is not None
        fa_res_s1 = first_crossing(oracle_residual_signal(tel_s1_b, p_s1), thr_res, settle_idx, 10) is not None
        fa_ssm_s1 = first_crossing(rolling_mean(ssm_score(base_ssm, tel_s1_b["y"], tel_s1_b["u_base"], device), 40), thr_ssm, settle_idx, 10) is not None
        fa_scakd_s1 = first_crossing(1.0 - np.min(ah_s1, axis=1), 1.0 - cfg.sync.diag_alpha_threshold, settle_idx, 15) is not None
        fa_scakd_now_s1 = first_crossing(1.0 - np.min(ah_s1_now, axis=1), 1.0 - cfg.sync.diag_alpha_threshold, settle_idx, 15) is not None

        results["scenario1_step_disturbance"] = {
            "fa_tracking_error": fa_track_s1,
            "fa_oracle_residual": fa_res_s1,
            "fa_baseline_ssm": fa_ssm_s1,
            "fa_scakd_with_w": fa_scakd_s1,
            "fa_scakd_without_w": fa_scakd_now_s1,
            "scakd_min_alpha_with_w": float(np.min(ah_s1[settle_idx:])),
            "scakd_min_alpha_without_w": float(np.min(ah_s1_now[settle_idx:])),
            "scakd_mean_alpha_post_dist": ah_s1[tel_s1_s["t"] >= 25.0].mean(axis=0).tolist(),
        }
        log.info(f"Scenario 1 (Step Dist, NO fault): FA -> track={fa_track_s1}, orRes={fa_res_s1}, SSM={fa_ssm_s1}, "
                 f"SCAKD(w)={fa_scakd_s1} (min_a={np.min(ah_s1[settle_idx:]):.3f}), "
                 f"SCAKD(no-w)={fa_scakd_now_s1} (min_a={np.min(ah_s1_now[settle_idx:]):.3f})")

        # --- Scenario 2: Simultaneous Step Disturbance (t=12s) + Actuator 0 Fault (t=28s -> 0.35) ---
        p_s2 = cfg.plant.replace(dist_amp=0.30, dist_freq=0.0, dist_onset=12.0)
        f_s2 = FaultConfig(t_fault=28.0, ramp_time=12.0, degrade_channels=[0], target_alphas=[0.35])
        tel_s2_b = simulate_hopf(p_s2, fault=f_s2, seed=2002)
        sc_s2 = SingularSCAKDController(koopman, cfg.sync, u_max=p_s2.u_max, enable_correction=True)
        tel_s2_s = simulate_hopf(p_s2, fault=f_s2, seed=2002, control_hook=sc_s2.step)
        ah_s2 = np.array([d["alpha_hat"] for d in tel_s2_s["diag_records"]])
        post2 = tel_s2_s["t"] >= 42.0
        results["scenario2_dist_plus_fault"] = {
            "pre_fault_min_alpha": float(np.min(ah_s2[(tel_s2_s["t"] >= 10.0) & (tel_s2_s["t"] < 28.0)])),
            "final_alpha_hat": ah_s2[-1].tolist(),
            "rms_err_blind": float(np.sqrt(np.mean(np.sum((tel_s2_b["x"][post2] - tel_s2_b["x_ref"][post2]) ** 2, axis=1)))),
            "rms_err_scakd": float(np.sqrt(np.mean(np.sum((tel_s2_s["x"][post2] - tel_s2_s["x_ref"][post2]) ** 2, axis=1)))),
        }
        log.info(f"Scenario 2 (Dist + Fault): pre_min_a={results['scenario2_dist_plus_fault']['pre_fault_min_alpha']:.3f}, "
                 f"final_a={np.round(ah_s2[-1], 3)}, RMS blind={results['scenario2_dist_plus_fault']['rms_err_blind']:.4f} "
                 f"-> SCAKD={results['scenario2_dist_plus_fault']['rms_err_scakd']:.4f}")

        # --- Scenario 3: Harmonic External Disturbance (omega_d=1.73, NO fault) ---
        p_s3 = cfg.plant.replace(dist_amp=0.25, dist_freq=1.73, dist_onset=15.0)
        sc_s3 = SingularSCAKDController(koopman, cfg.sync, u_max=p_s3.u_max, enable_correction=True)
        tel_s3_s = simulate_hopf(p_s3, fault=None, seed=2003, control_hook=sc_s3.step)
        ah_s3 = np.array([d["alpha_hat"] for d in tel_s3_s["diag_records"]])
        fa_s3 = first_crossing(1.0 - np.min(ah_s3, axis=1), 1.0 - cfg.sync.diag_alpha_threshold, settle_idx, 15) is not None
        results["scenario3_harmonic_disturbance"] = {
            "fa_scakd": fa_s3,
            "min_alpha_hat": float(np.min(ah_s3[settle_idx:])),
            "mean_alpha_hat": ah_s3[tel_s3_s["t"] >= 20.0].mean(axis=0).tolist(),
        }
        log.info(f"Scenario 3 (Harmonic Dist, NO fault): FA={fa_s3}, min_a={np.min(ah_s3[settle_idx:]):.3f}")

        # --- Scenario 4: Dual-Actuator Simultaneous Degradation (ch0->0.45, ch1->0.60) ---
        f_s4 = FaultConfig(t_fault=22.0, ramp_time=12.0, degrade_channels=[0, 1], target_alphas=[0.45, 0.60])
        tel_s4_b = simulate_hopf(cfg.plant, fault=f_s4, seed=2004)
        sc_s4 = SingularSCAKDController(koopman, cfg.sync, u_max=cfg.plant.u_max, enable_correction=True)
        tel_s4_s = simulate_hopf(cfg.plant, fault=f_s4, seed=2004, control_hook=sc_s4.step)
        ah_s4 = np.array([d["alpha_hat"] for d in tel_s4_s["diag_records"]])
        post4 = tel_s4_s["t"] >= 38.0
        results["scenario4_dual_fault"] = {
            "true_final": [0.45, 0.60, 1.0],
            "final_alpha_hat": ah_s4[-1].tolist(),
            "mae_all_channels_post": float(np.mean(np.abs(ah_s4[post4] - tel_s4_s["alpha_traj"][post4]))),
            "rms_err_blind": float(np.sqrt(np.mean(np.sum((tel_s4_b["x"][post4] - tel_s4_b["x_ref"][post4]) ** 2, axis=1)))),
            "rms_err_scakd": float(np.sqrt(np.mean(np.sum((tel_s4_s["x"][post4] - tel_s4_s["x_ref"][post4]) ** 2, axis=1)))),
        }
        log.info(f"Scenario 4 (Dual Fault [0.45,0.60,1.0]): final_a={np.round(ah_s4[-1], 3)}, "
                 f"RMS blind={results['scenario4_dual_fault']['rms_err_blind']:.4f} -> SCAKD={results['scenario4_dual_fault']['rms_err_scakd']:.4f}")

        # --- Scenario 5: Severe Physically Infeasible Fault (demand=0.78, alpha_0 -> 0.10) ---
        p_s5 = cfg.plant.replace(demand_fraction_of_healthy_ams=0.78)
        f_s5 = FaultConfig(t_fault=22.0, ramp_time=12.0, degrade_channels=[0], target_alphas=[0.10])
        tel_s5_b = simulate_hopf(p_s5, fault=f_s5, seed=2005)
        sc_s5_nohom = SingularSCAKDController(koopman, cfg.sync, u_max=p_s5.u_max, enable_correction=True, enable_homotopy=False)
        tel_s5_nohom = simulate_hopf(p_s5, fault=f_s5, seed=2005, control_hook=sc_s5_nohom.step)
        sc_s5_hom = SingularSCAKDController(koopman, cfg.sync, u_max=p_s5.u_max, enable_correction=True, enable_homotopy=True)
        tel_s5_hom = simulate_hopf(p_s5, fault=f_s5, seed=2005, control_hook=sc_s5_hom.step)
        post5 = tel_s5_b["t"] >= 38.0
        results["scenario5_infeasible_fault"] = {
            "rms_err_blind": float(np.sqrt(np.mean(np.sum((tel_s5_b["x"][post5] - tel_s5_b["x_ref"][post5]) ** 2, axis=1)))),
            "rms_err_scakd_nohom": float(np.sqrt(np.mean(np.sum((tel_s5_nohom["x"][post5] - tel_s5_nohom["x_ref"][post5]) ** 2, axis=1)))),
            "rms_err_scakd_hom": float(np.sqrt(np.mean(np.sum((tel_s5_hom["x"][post5] - tel_s5_hom["x_ref"][post5]) ** 2, axis=1)))),
            "sat_blind": float(np.mean(tel_s5_b["sat_ratio"][post5] >= 0.999)),
            "sat_scakd_nohom": float(np.mean(tel_s5_nohom["sat_ratio"][post5] >= 0.999)),
            "sat_scakd_hom": float(np.mean(tel_s5_hom["sat_ratio"][post5] >= 0.999)),
            "max_eint_blind": float(np.max(np.linalg.norm(tel_s5_b["e_int"][post5], axis=1))),
            "max_eint_hom": float(np.max(np.linalg.norm(tel_s5_hom["e_int"][post5], axis=1))),
        }
        log.info(f"Scenario 5 (Infeasible alpha0->0.10): RMS blind={results['scenario5_infeasible_fault']['rms_err_blind']:.4f}, "
                 f"SCAKD(no-hom)={results['scenario5_infeasible_fault']['rms_err_scakd_nohom']:.4f}, "
                 f"SCAKD(hom)={results['scenario5_infeasible_fault']['rms_err_scakd_hom']:.4f} | "
                 f"Sat: blind={results['scenario5_infeasible_fault']['sat_blind']:.2f}, nohom={results['scenario5_infeasible_fault']['sat_scakd_nohom']:.2f}, hom={results['scenario5_infeasible_fault']['sat_scakd_hom']:.2f}")

        ad = ledger.paths.artifacts_dir(run.run_dir)
        ad.mkdir(parents=True, exist_ok=True)
        with open(ad / "iter03_summary.json", "w") as f:
            json.dump(results, f, indent=2)

        # ---- 2x2 Publication Figure ----
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
        t1 = tel_s1_s["t"]
        # (a) Confounder rejection: Step disturbance, NO fault
        axs[0, 0].plot(t1, ah_s1[:, 0], "g-", lw=2, label=r"SCAKD w/ $\hat{w}$: $\hat{\alpha}_1$")
        axs[0, 0].plot(t1, ah_s1[:, 1], "g--", lw=1.4, alpha=0.8, label=r"SCAKD w/ $\hat{w}$: $\hat{\alpha}_2$")
        axs[0, 0].plot(t1, ah_s1_now[:, 0], "r-", lw=1.8, alpha=0.85, label=r"Ablation (no $\hat{w}$): $\hat{\alpha}_1$")
        axs[0, 0].plot(t1, ah_s1_now[:, 1], "r:", lw=1.4, alpha=0.85, label=r"Ablation (no $\hat{w}$): $\hat{\alpha}_2$")
        axs[0, 0].axvline(15.0, color="k", ls="--", label="External step load $w_{ext}$ (t=15s)")
        axs[0, 0].axhline(cfg.sync.diag_alpha_threshold, color="gray", ls=":", label="Alarm threshold")
        axs[0, 0].set_ylim(0.5, 1.06)
        axs[0, 0].set_title("(a) Confounder Separation: External Load (No Actuator Fault)")
        axs[0, 0].set_xlabel("Time (s)"); axs[0, 0].set_ylabel(r"Estimated $\hat{\alpha}_i(t)$")
        axs[0, 0].legend(fontsize=8); axs[0, 0].grid(True, alpha=0.4)

        # (b) Simultaneous Disturbance + Actuator 0 Degradation
        t2 = tel_s2_s["t"]
        axs[0, 1].plot(t2, tel_s2_s["alpha_traj"][:, 0], "k--", lw=2, label=r"True $\alpha_1(t)$")
        axs[0, 1].plot(t2, ah_s2[:, 0], "r-", lw=2, label=r"SCAKD $\hat{\alpha}_1$")
        axs[0, 1].plot(t2, ah_s2[:, 1], "b-", lw=1.4, label=r"SCAKD $\hat{\alpha}_2$")
        axs[0, 1].plot(t2, ah_s2[:, 2], "g-", lw=1.4, label=r"SCAKD $\hat{\alpha}_3$")
        axs[0, 1].axvline(12.0, color="orange", ls="--", label="Step load $w_{ext}$ (t=12s)")
        axs[0, 1].axvline(28.0, color="gray", ls=":", label="Actuator 1 fault (t=28s)")
        axs[0, 1].set_ylim(0.2, 1.06)
        axs[0, 1].set_title("(b) Simultaneous External Disturbance + Actuator Fault")
        axs[0, 1].set_xlabel("Time (s)"); axs[0, 1].set_ylabel(r"Estimated $\hat{\alpha}_i(t)$")
        axs[0, 1].legend(fontsize=8); axs[0, 1].grid(True, alpha=0.4)

        # (c) Dual-Actuator Simultaneous Degradation
        t4 = tel_s4_s["t"]
        axs[1, 0].plot(t4, tel_s4_s["alpha_traj"][:, 0], "r--", lw=1.6, label=r"True $\alpha_1\to 0.45$")
        axs[1, 0].plot(t4, ah_s4[:, 0], "r-", lw=2, label=r"SCAKD $\hat{\alpha}_1$")
        axs[1, 0].plot(t4, tel_s4_s["alpha_traj"][:, 1], "b--", lw=1.6, label=r"True $\alpha_2\to 0.60$")
        axs[1, 0].plot(t4, ah_s4[:, 1], "b-", lw=2, label=r"SCAKD $\hat{\alpha}_2$")
        axs[1, 0].plot(t4, ah_s4[:, 2], "g-", lw=1.8, label=r"SCAKD $\hat{\alpha}_3$ (healthy)")
        axs[1, 0].axvline(22.0, color="gray", ls=":")
        axs[1, 0].set_ylim(0.3, 1.06)
        axs[1, 0].set_title("(c) Dual-Actuator Simultaneous Isolation")
        axs[1, 0].set_xlabel("Time (s)"); axs[1, 0].set_ylabel(r"Effectiveness $\alpha_i(t)$")
        axs[1, 0].legend(fontsize=8, ncol=2); axs[1, 0].grid(True, alpha=0.4)

        # (d) Severe Infeasible Fault: Phase portrait & tracking protection
        t5 = tel_s5_b["t"]
        eb5 = rolling_mean(np.linalg.norm(tel_s5_b["x"] - tel_s5_b["x_ref"], axis=1), 50)
        en5 = rolling_mean(np.linalg.norm(tel_s5_nohom["x"] - tel_s5_nohom["x_ref"], axis=1), 50)
        eh5 = rolling_mean(np.linalg.norm(tel_s5_hom["x"] - tel_s5_hom["x_ref"], axis=1), 50)
        axs[1, 1].plot(t5, eb5, "r-", lw=2, label="Blind nominal")
        axs[1, 1].plot(t5, en5, "b--", lw=1.8, label="SCAKD (no AMS homotopy)")
        axs[1, 1].plot(t5, eh5, "g-", lw=2, label="SCAKD (with AMS homotopy)")
        axs[1, 1].axvline(22.0, color="gray", ls=":")
        axs[1, 1].set_title(r"(d) Physically Infeasible Fault ($\alpha_1\to 0.10$, demand=0.78)")
        axs[1, 1].set_xlabel("Time (s)"); axs[1, 1].set_ylabel("Rolling tracking error")
        axs[1, 1].legend(fontsize=8); axs[1, 1].grid(True, alpha=0.4)

        fig.tight_layout()
        fig.savefig(ad / "iter03_confounders_stress.png", dpi=200)
        fig.savefig(root / "reports" / "figures" / "iter03_confounders_stress.png", dpi=200)
        plt.close(fig)

        run.mark_complete()
        log.close()
        print("Iteration 3 complete!")


if __name__ == "__main__":
    main()
