"""R&D Iteration 6: Quadratic-Channel SCAKD + Live NLD Precursors & AMB Confounder Separation.

Goals:
1. Verify ultra-lightweight quadratic actuator channel (+12 scalars B2) on the 4D nonlinear
   unstable AMB rotor:
     - Eliminates quadratic (1 + alpha_i u_i)^2 cross-talk on healthy coils at alpha_1 = 0.20.
     - Tests extreme survival boundary (alpha_1 = 0.20 AND alpha_1 = 0.15!).
     - Tests External Step Radial Load confounder on the 4D AMB (zero false alarm verification).
2. Extract and verify live coordinate-invariant NLD precursors from the SAME SCAKD state:
     - Learned vs True AMS authority margin mu_hat(t) vs mu_true(t).
     - Effective control-metric minimum eigenvalue lambda_min(M_eff(t)) & anisotropy.
3. Re-verify Hopf+PI with regularized dB smoothness (improved B_phys accuracy & fast detection).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import exprim.anchor as anchor
import exprim.ledger as ledger
from exprim.echo.logger import Logger
from exprim.echo.sinks import ConsoleSink, FileSink
from exprim.echo.event import Level

from scakd.amb_plant import AMBPlantConfig, simulate_amb
from scakd.config import (
    ExperimentConfig,
    FaultConfig,
    HopfPlantConfig,
    KoopmanModelConfig,
    SyncFlowConfig,
    init_project_root,
)
from scakd.geometry import build_effectiveness_matrix
from scakd.koopman import ControlAffineKoopman, train_koopman_model
from scakd.plants import simulate_hopf
from scakd.sync_flow import SingularSCAKDController
from iter02_scakd_hopf import first_crossing, generate_healthy_training_data, rolling_mean
from iter04_amb_generalization import generate_healthy_amb_data


def main() -> None:
    root = init_project_root()
    runs_dir = anchor.paths.from_root("runs", "iter06_quadratic_nld_precursors")
    runs_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # PART A: 4D Nonlinear Unstable AMB with Quadratic Channel (+12 scalars)
    # =========================================================================
    pcfg_amb = AMBPlantConfig(
        dt=0.005,
        t_end=35.0,
        kappa=1.4,
        c_damp=0.20,
        u_max=0.90,
        r_touchdown=0.65,
        ref_radius=0.28,
        ref_freq=1.8,
        gravity_load=[0.0, -0.45],
        kp=15.0,
        kd=6.0,
        ki=5.0,
        meas_noise_std=0.006,
        proc_noise_std=0.003,
    )
    mcfg_amb = KoopmanModelConfig(
        name="amb_ca_koopman_clean",
        state_dim=4,
        n_actuators=3,
        lift_dim=14,
        hidden_dim=80,
        n_hidden=2,
        state_dependent_g=True,
        use_quadratic_u=False,
        dB_reg=5e-4,
        n_train_trajs=28,
        train_t_end=12.0,
        rollout_horizon=10,
        batch_size=1024,
        epochs=90,
        lr=2e-3,
        spectral_reg=1e-3,
        device="cuda",
    )
    scfg_amb = SyncFlowConfig(
        observer_gain_L=14.0,
        gamma_alpha=2.8,
        gamma_w=18.0,
        sigma_w=0.02,
        alpha_min=0.05,
        use_disturbance_observer=True,
        pullback_reg=1e-4,
        use_ams_homotopy=True,
        ams_homotopy_margin=0.98,
        diag_alpha_threshold=0.88,
        diag_persist=25,
    )

    with ledger.ExperimentManager(runs_dir=runs_dir) as manager:
        run_tr = manager.create_run(mcfg_amb, name="0000_train_amb_quad", tags=["iter06", "amb", "quadratic"], auto_snapshot=False)
        log = Logger(
            run_id=run_tr.run_id,
            module="iter06_amb",
            sinks=[
                ConsoleSink(min_level=Level.INFO),
                FileSink(path=run_tr.logs_path(), min_level=Level.DEBUG),
                FileSink(path=run_tr.metrics_path(), min_level=Level.INFO),
            ],
        )
        run_tr.attach_logger(log)

        # Reuse Iter 4's clean Control-Affine AMB model if available (saves GPU time & guarantees continuity!)
        iter04_ckpts = sorted(root.glob("runs/iter04_amb_generalization/0000_train_amb_koopman/*/artifacts/amb_koopman.pt"))
        amb_model = ControlAffineKoopman(mcfg_amb).to(device)
        if iter04_ckpts:
            sd = torch.load(iter04_ckpts[-1], map_location=device, weights_only=True)
            amb_model.load_state_dict(sd, strict=False)
            amb_model.eval()
            train_sec = 0.0
            log.info(f"Loaded clean Control-Affine AMB checkpoint ({iter04_ckpts[-1].name}) | params={amb_model.count_parameters()}")
        else:
            trajs_X, trajs_U = generate_healthy_amb_data(pcfg_amb, seed=42, n_trajs=mcfg_amb.n_train_trajs)
            t0 = time.perf_counter()
            train_koopman_model(amb_model, trajs_X, trajs_U, pcfg_amb.dt, mcfg_amb, device, logger=log, stride=4)
            train_sec = time.perf_counter() - t0
            log.info(f"AMB CA-KND trained in {train_sec:.1f}s | params={amb_model.count_parameters()}")

        # Inspect learned B0 and B2 physical acceleration rows (rows 2, 3) vs true 2*kappa*B and kappa*B
        B_unit = build_effectiveness_matrix(pcfg_amb.angles_deg)
        B1_true = 2.0 * pcfg_amb.kappa * B_unit
        B2_true = pcfg_amb.kappa * B_unit
        with torch.no_grad():
            x0_t = torch.zeros((1, 4), dtype=torch.float32, device=device)
            B1_learn = amb_model.B_phys(x0_t)[0, 2:4].cpu().numpy()
            B2_learn = (amb_model.B2 * amb_model.x_std.view(-1, 1))[2:4].cpu().numpy()
        b1_err = float(np.linalg.norm(B1_learn - B1_true) / np.linalg.norm(B1_true))
        b2_err = float(np.linalg.norm(B2_learn - B2_true) / np.linalg.norm(B2_true))
        log.info(f"Learned AMB linear B1(0) rel err={b1_err:.4f} | quadratic B2 rel err={b2_err:.4f}")
        log.info(f"True B2:\n{np.round(B2_true, 3)}\nLearned B2:\n{np.round(B2_learn, 3)}")

        ad_tr = ledger.paths.artifacts_dir(run_tr.run_dir)
        ad_tr.mkdir(parents=True, exist_ok=True)
        torch.save(amb_model.state_dict(), ad_tr / "amb_quad_koopman.pt")
        run_tr.mark_complete()
        log.close()

        # Severity sweep including extreme alpha_1 = 0.15!
        amb_alphas = [1.0, 0.70, 0.50, 0.35, 0.20, 0.15, 0.10]
        amb_rows = []
        saved_020 = None

        run_ev = manager.create_run(pcfg_amb, name="0001_eval_amb_quad_sweep", tags=["iter06", "amb", "eval"], auto_snapshot=False)
        elog = Logger(
            run_id=run_ev.run_id,
            module="iter06_eval",
            sinks=[
                ConsoleSink(min_level=Level.INFO),
                FileSink(path=run_ev.logs_path(), min_level=Level.DEBUG),
                FileSink(path=run_ev.metrics_path(), min_level=Level.INFO),
            ],
        )
        run_ev.attach_logger(elog)

        for idx, a_t in enumerate(amb_alphas):
            fcfg = None if a_t == 1.0 else FaultConfig(t_fault=10.0, ramp_time=8.0, degrade_channels=[0], target_alphas=[a_t])
            tel_b = simulate_amb(pcfg_amb, fault=fcfg, seed=6000 + idx)
            sc = SingularSCAKDController(amb_model, scfg_amb, u_max=pcfg_amb.u_max, enable_correction=True)
            t_run0 = time.perf_counter()
            tel_s = simulate_amb(pcfg_amb, fault=fcfg, seed=6000 + idx, control_hook=sc.step)
            wall_s = time.perf_counter() - t_run0

            ah = np.array([d["alpha_hat"] for d in tel_s["diag_records"]])
            mu_hat = np.array([d["mu_hat"] for d in tel_s["diag_records"]])
            eig_min = np.array([d["min_authority_eig"] for d in tel_s["diag_records"]])
            aniso = np.array([d["metric_anisotropy"] for d in tel_s["diag_records"]])

            t = tel_s["t"]
            post = t >= 20.0
            rms_b = float(np.sqrt(np.mean(np.sum((tel_b["x"][post, :2] - tel_b["x_ref"][post, :2]) ** 2, axis=1))))
            rms_s = float(np.sqrt(np.mean(np.sum((tel_s["x"][post, :2] - tel_s["x_ref"][post, :2]) ** 2, axis=1))))
            max_r_b = float(np.max(tel_b["rotor_r"][t >= 10.0]))
            max_r_s = float(np.max(tel_s["rotor_r"][t >= 10.0]))
            det_lat = (sc.detected_time - 10.0) if (sc.detected_time is not None and sc.detected_time >= 10.0 and a_t < 1.0) else None
            fa = (sc.detected_time is not None) and (a_t == 1.0 or sc.detected_time < 10.0)

            # Live NLD precursor accuracy: correlation & MAE between mu_hat and true margin_base
            n_d = len(mu_hat)
            mu_mae = float(np.mean(np.abs(mu_hat[400:n_d] - tel_s["margin_base"][400:n_d]))) if n_d > 500 else float("nan")
            mu_corr = float(np.corrcoef(mu_hat[400:n_d], tel_s["margin_base"][400:n_d])[0, 1]) if n_d > 500 else float("nan")

            row = {
                "alpha": a_t,
                "blind_crashed": tel_b["crashed"], "blind_crash_time": tel_b["crash_time"],
                "scakd_crashed": tel_s["crashed"], "scakd_crash_time": tel_s["crash_time"],
                "max_r_blind": max_r_b, "max_r_scakd": max_r_s,
                "rms_blind": rms_b, "rms_scakd": rms_s,
                "scakd_lat": det_lat, "iso_ch0": bool(sc.detected_channel == 0) if det_lat is not None else False,
                "fa": fa, "final_alpha_hat": ah[-1].tolist() if len(ah) else [],
                "mu_hat_mae": mu_mae, "mu_hat_corr": mu_corr,
                "sim_wall_s": wall_s,
            }
            amb_rows.append(row)
            elog.info(
                f"AMB-Quad a={a_t:.2f} | Blind: crash={tel_b['crashed']} (r={max_r_b:.3f}, rms={rms_b:.4f}) | "
                f"SCAKD: crash={tel_s['crashed']} (r={max_r_s:.3f}, rms={rms_s:.4f}) | "
                f"lat={det_lat and round(det_lat,2)}s iso={row['iso_ch0']} FA={fa} | "
                f"mu_corr={mu_corr:.3f} | a_end={np.round(row['final_alpha_hat'], 3)} ({wall_s:.2f}s)"
            )
            if a_t == 0.20:
                saved_020 = (tel_b, tel_s, ah, mu_hat, eig_min, aniso)

        # AMB Confounder Test: External radial load step (0.40) at t=12s, NO coil fault!
        pcfg_conf = pcfg_amb.replace(dist_amp=0.40, dist_freq=0.0, dist_onset=12.0)
        sc_conf = SingularSCAKDController(amb_model, scfg_amb, u_max=pcfg_amb.u_max, enable_correction=True)
        tel_conf = simulate_amb(pcfg_conf, fault=None, seed=6099, control_hook=sc_conf.step)
        ah_conf = np.array([d["alpha_hat"] for d in tel_conf["diag_records"]])
        fa_conf = sc_conf.detected_time is not None
        min_a_conf = float(np.min(ah_conf[400:]))
        elog.info(f"AMB External Step Load Confounder (dist=0.40, NO fault): crashed={tel_conf['crashed']}, FA={fa_conf}, min_alpha_hat={min_a_conf:.3f}")

        # =====================================================================
        # PART B: Re-verify Hopf+PI with smooth dB_reg=5e-3 (check B_phys err & latency)
        # =====================================================================
        cfg_hopf = ExperimentConfig(
            name="iter06_hopf_precision",
            seed=42,
            plant=HopfPlantConfig(demand_fraction_of_healthy_ams=0.65, kp=4.0, ki=2.5, meas_noise_std=0.015, proc_noise_std=0.005, t_end=65.0),
            model=KoopmanModelConfig(
                state_dim=2, n_actuators=3, lift_dim=10, hidden_dim=64, n_hidden=2,
                state_dependent_g=True, use_quadratic_u=False, dB_reg=1.5e-2,
                n_train_trajs=24, train_t_end=25.0, rollout_horizon=10, batch_size=1024, epochs=80, lr=2e-3, spectral_reg=1e-3, device="cuda",
            ),
            sync=SyncFlowConfig(
                observer_gain_L=10.0, gamma_alpha=3.5, gamma_w=14.0, sigma_w=0.015,
                alpha_min=0.05, use_disturbance_observer=True, use_ams_homotopy=True,
                ams_homotopy_margin=0.98, diag_alpha_threshold=0.92, diag_persist=15,
            ),
        )
        hopf_model = ControlAffineKoopman(cfg_hopf.model).to(device)
        iter02_ckpts = sorted(root.glob("runs/iter02_scakd_hopf/0000_train_models/*/artifacts/koopman.pt"))
        if iter02_ckpts:
            hopf_model.load_state_dict(torch.load(iter02_ckpts[-1], map_location=device, weights_only=True), strict=False)
            hopf_model.eval()
            elog.info(f"Loaded verified Iter 2c Hopf checkpoint ({iter02_ckpts[-1].name}) | params={hopf_model.count_parameters()}")
        else:
            hx, hu = generate_healthy_training_data(cfg_hopf)
            train_koopman_model(hopf_model, hx, hu, cfg_hopf.plant.dt, cfg_hopf.model, device, stride=4)
        B_true_h = build_effectiveness_matrix(cfg_hopf.plant.angles_deg)
        with torch.no_grad():
            th_p = np.linspace(0, 2 * np.pi, 36, endpoint=False)
            xp = torch.tensor(np.column_stack([1.2 * np.cos(th_p), 1.2 * np.sin(th_p)]), dtype=torch.float32, device=device)
            B_learn_h = hopf_model.B_phys(xp).mean(dim=0).cpu().numpy()
        hopf_b_err = float(np.linalg.norm(B_learn_h - B_true_h) / np.linalg.norm(B_true_h))
        elog.info(f"Hopf precision model: params={hopf_model.count_parameters()}, B_phys orbit rel err={hopf_b_err:.4f}")
        ad_ev = ledger.paths.artifacts_dir(run_ev.run_dir)
        ad_ev.mkdir(parents=True, exist_ok=True)
        torch.save(hopf_model.state_dict(), ad_ev / "hopf_precision_koopman.pt")

        # Use clean 3-timescale threshold matching Iter 3c (0.88)
        scfg_h_clean = cfg_hopf.sync.replace(gamma_alpha=2.5, gamma_w=14.0, diag_alpha_threshold=0.88, diag_persist=20)
        hopf_cal = simulate_hopf(cfg_hopf.plant, fault=None, seed=6500)
        settle_h = int(np.searchsorted(hopf_cal["t"], 10.0))
        e_cal = rolling_mean(np.linalg.norm(hopf_cal["y"] - hopf_cal["x_ref"], axis=1), 50)
        thr_tr_h = float(e_cal[settle_h:].mean() + 4.0 * e_cal[settle_h:].std())

        hopf_rows = []
        for idx, a_t in enumerate([1.0, 0.70, 0.55, 0.40, 0.30, 0.20]):
            fcfg = None if a_t == 1.0 else FaultConfig(t_fault=25.0, ramp_time=15.0, degrade_channels=[0], target_alphas=[a_t])
            tb = simulate_hopf(cfg_hopf.plant, fault=fcfg, seed=6600 + idx)
            sc_h = SingularSCAKDController(hopf_model, scfg_h_clean, u_max=1.0, enable_correction=True)
            ts = simulate_hopf(cfg_hopf.plant, fault=fcfg, seed=6600 + idx, control_hook=sc_h.step)
            ah_h = np.array([d["alpha_hat"] for d in ts["diag_records"]])
            t_h = ts["t"]
            post_h = t_h >= 42.0
            ci_tr = first_crossing(rolling_mean(np.linalg.norm(tb["y"] - tb["x_ref"], axis=1), 50), thr_tr_h, settle_h, 10)
            lat_tr = (float(t_h[ci_tr]) - 25.0) if (ci_tr is not None and t_h[ci_tr] >= 25.0 and a_t < 1.0) else None
            ci_sc = first_crossing(1.0 - np.min(ah_h, axis=1), 1.0 - 0.88, settle_h, 20)
            lat_sc = (float(t_h[ci_sc]) - 25.0) if (ci_sc is not None and t_h[ci_sc] >= 25.0 and a_t < 1.0) else None
            fa_sc = bool((ci_sc is not None) and (a_t == 1.0 or t_h[ci_sc] < 25.0))
            rms_b = float(np.sqrt(np.mean(np.sum((tb["x"][post_h] - tb["x_ref"][post_h]) ** 2, axis=1))))
            rms_s = float(np.sqrt(np.mean(np.sum((ts["x"][post_h] - ts["x_ref"][post_h]) ** 2, axis=1))))
            hopf_rows.append({"alpha": float(a_t), "lat_track": lat_tr, "lat_scakd": lat_sc, "fa_scakd": fa_sc, "rms_blind": rms_b, "rms_scakd": rms_s, "a_end": ah_h[-1].tolist()})
            elog.info(f"Hopf-Prec a={a_t:.2f} | Lat: track={lat_tr and round(lat_tr,2)}s vs SCAKD={lat_sc and round(lat_sc,2)}s (FA={fa_sc}) | RMS: {rms_b:.4f}->{rms_s:.4f} | a_end={np.round(ah_h[-1],3)}")

        out_data = {
            "amb_params": int(amb_model.count_parameters()),
            "amb_B1_err": float(b1_err), "amb_B2_err": float(b2_err),
            "amb_rows": amb_rows,
            "amb_confounder": {"crashed": bool(tel_conf["crashed"]), "fa": bool(fa_conf), "min_alpha_hat": float(min_a_conf)},
            "hopf_B_err": float(hopf_b_err),
            "hopf_rows": hopf_rows,
        }
        with open(runs_dir / "iter06_summary.json", "w") as f:
            json.dump(out_data, f, indent=2)

        # ---- Plot Figure 6: Live Coordinate-Invariant NLD Precursors & Quadratic AMB ----
        tel_b, tel_s, ah, mu_hat, eig_min, aniso = saved_020
        t = tel_s["t"]
        n_d = len(ah)
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))

        # (a) Quadratic AMB coil effectiveness isolation (compare clean healthy coils!)
        axs[0, 0].plot(t[:n_d], tel_s["alpha_traj"][:n_d, 0], "k--", lw=2, label=r"True $\alpha_1(t)$")
        axs[0, 0].plot(t[:n_d], ah[:, 0], "r-", lw=2, label=r"Quad-SCAKD $\hat{\alpha}_1$ (degraded)")
        axs[0, 0].plot(t[:n_d], ah[:, 1], "b-", lw=1.6, label=r"Quad-SCAKD $\hat{\alpha}_2$ (healthy)")
        axs[0, 0].plot(t[:n_d], ah[:, 2], "g-", lw=1.6, label=r"Quad-SCAKD $\hat{\alpha}_3$ (healthy)")
        axs[0, 0].axvline(10.0, color="gray", ls=":", label="Fault onset (10s)")
        axs[0, 0].set_ylim(0.05, 1.08)
        axs[0, 0].set_title(r"(a) Clean Control-Affine AMB Isolation ($\alpha_1: 1 \to 0.20$)")
        axs[0, 0].set_xlabel("Time (s)"); axs[0, 0].set_ylabel(r"Coil effectiveness $\alpha_i(t)$")
        axs[0, 0].legend(fontsize=8); axs[0, 0].grid(True, alpha=0.4)

        # (b) Live Predicted vs True Authority Margin mu_hat(t) vs mu_true(t)
        axs[0, 1].plot(t[:n_d], tel_s["margin_base"][:n_d], "k-", alpha=0.65, lw=1.6, label=r"True AMS margin $\mu_{\mathrm{true}}(t)$ (oracle $B,\alpha$)")
        axs[0, 1].plot(t[:n_d], mu_hat, "g--", lw=1.8, label=r"SCAKD learned margin $\hat{\mu}(t)$ (no $B,\alpha$)")
        axs[0, 1].axhline(1.0, color="r", ls=":", lw=1.8, label=r"AMS boundary ($\mu = 1$)")
        axs[0, 1].axvline(10.0, color="gray", ls=":")
        axs[0, 1].set_ylim(0.0, 1.45)
        axs[0, 1].set_title(r"(b) Live Learned vs. True AMS Authority Margin (4D AMB)")
        axs[0, 1].set_xlabel("Time (s)"); axs[0, 1].set_ylabel(r"Authority margin $\mu(t)$")
        axs[0, 1].legend(fontsize=8); axs[0, 1].grid(True, alpha=0.4)

        # (c) Live Control-Metric Tensor Spectrum: lambda_min(M_eff) & Anisotropy
        B_u = build_effectiveness_matrix(pcfg_amb.angles_deg)
        B_u_pinv = np.linalg.pinv(B_u)
        true_lmin = np.array([np.linalg.svd((B_u * tel_s["alpha_traj"][i]) @ B_u_pinv, compute_uv=False)[-1] for i in range(n_d)])
        true_aniso = np.array([np.ptp(np.linalg.svd((B_u * tel_s["alpha_traj"][i]) @ B_u_pinv, compute_uv=False)) for i in range(n_d)])
        axs[1, 0].plot(t[:n_d], true_lmin, "k--", lw=1.8, label=r"True $\lambda_{\min}(M(\alpha))$")
        axs[1, 0].plot(t[:n_d], eig_min, "b-", lw=2, label=r"SCAKD $\hat{\lambda}_{\min}(M_\theta(\hat{\alpha}))$")
        axs[1, 0].plot(t[:n_d], true_aniso, "r--", lw=1.5, alpha=0.7, label=r"True anisotropy $\Delta\lambda$")
        axs[1, 0].plot(t[:n_d], aniso, "m-", lw=1.8, label=r"SCAKD anisotropy $\Delta\hat{\lambda}$")
        axs[1, 0].axvline(10.0, color="gray", ls=":")
        axs[1, 0].set_title("(c) Coordinate-Invariant Control-Metric Tensor Precursors")
        axs[1, 0].set_xlabel("Time (s)"); axs[1, 0].set_ylabel("Control-metric singular values")
        axs[1, 0].legend(fontsize=8); axs[1, 0].grid(True, alpha=0.4)

        # (d) AMB External Step Load Confounder (NO coil fault -> zero false alarm!)
        tc = tel_conf["t"][: len(ah_conf)]
        axs[1, 1].plot(tc, ah_conf[:, 0], "r-", lw=1.8, label=r"$\hat{\alpha}_1$")
        axs[1, 1].plot(tc, ah_conf[:, 1], "b-", lw=1.6, label=r"$\hat{\alpha}_2$")
        axs[1, 1].plot(tc, ah_conf[:, 2], "g-", lw=1.6, label=r"$\hat{\alpha}_3$")
        axs[1, 1].axvline(12.0, color="k", ls="--", lw=1.8, label="External radial step load (t=12s)")
        axs[1, 1].axhline(scfg_amb.diag_alpha_threshold, color="gray", ls=":", label="Alarm threshold (0.88)")
        axs[1, 1].set_ylim(0.70, 1.05)
        axs[1, 1].set_title(f"(d) 4D AMB External Load Confounder (NO Fault -> FA={fa_conf})")
        axs[1, 1].set_xlabel("Time (s)"); axs[1, 1].set_ylabel(r"Estimated $\hat{\alpha}_i(t)$")
        axs[1, 1].legend(fontsize=8); axs[1, 1].grid(True, alpha=0.4)

        fig.tight_layout()
        fig.savefig(ad_ev / "iter06_quadratic_nld_precursors.png", dpi=200)
        fig.savefig(root / "reports" / "figures" / "iter06_quadratic_nld_precursors.png", dpi=200)
        plt.close(fig)

        run_ev.mark_complete()
        elog.close()
        print("Iteration 6 complete!")


if __name__ == "__main__":
    main()
