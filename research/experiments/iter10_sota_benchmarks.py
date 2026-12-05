"""R&D Iteration 10: Extensive Head-to-Head SOTA Benchmark & Energy/Effort Audit.

Benchmarks our Singular Unified SCAKD pipeline against 5 strong baselines across BOTH
Plant 1 (Noisy PI-Masked 2D Hopf/Stuart-Landau Oscillator) and Plant 2 (4D Nonlinear
Open-Loop Unstable Active Magnetic Bearing Rotor):

  1. Blind Nominal        (lower bound: u_cmd = u_base)
  2. DOB-SMC              (Robust Non-Isolating SOTA: Disturbance Observer + Sliding Mode, blind B+)
  3. Stitched SSM+RLS-RPI (Data-Driven Two-Stage Stitched SOTA: Neural SSM + CUSUM -> RLS + Exact-RPI)
  4. SCAKD Unified        (OURS: Singular 3-timescale Riemannian Koopman sync-pullback, data-only!)
  5. Analytical EKF-RPI   (Model-Based SOTA: Exact analytical f(x), B(x) augmented EKF + Exact-RPI)
  6. Oracle Exact-RPI     (Theoretical Upper Bound: Exact B + ground-truth alpha(t) + Exact-RPI)

Audits every individual performance dimension across 5 Monte Carlo seeds per regime:
  - Detection latency (abrupt step fault AND gradual ramp) & channel isolation accuracy (%)
  - False-alarm rate on healthy telemetry AND external step-load confounders (%)
  - Compensation quality: post-fault RMS error, peak transient overshoot, recovery time (s), alpha MAE
  - Control effort & energy: Energy spent E_u = int ||u||^2 dt, healthy overhead, peak power,
    smoothness / chattering Total Variation TV(u) = sum ||du||, saturation fraction
  - Safety: 4D AMB crash rate (%) and max rotor excursion r_max
  - Online CPU latency (us/step) & memory footprint (params / KB).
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
from scakd.baselines import (
    AnalyticalEKFRPIController,
    DOBSmcController,
    DiscreteBaselineSSM,
    OracleExactRPIController,
    StitchedSSMRLSRPIController,
    calibrate_ssm_cusum,
    compute_audit_metrics,
    train_discrete_ssm,
)
from scakd.config import FaultConfig, HopfPlantConfig, KoopmanModelConfig, SyncFlowConfig, init_project_root
from scakd.geometry import build_effectiveness_matrix
from scakd.koopman import ControlAffineKoopman
from scakd.plants import build_alpha_schedule, simulate_hopf
from scakd.sync_flow import SingularSCAKDController


def make_learned_drift_and_B(model: ControlAffineKoopman):
    """Extract pure-NumPy learned healthy drift f_hat(x) and base B_phys from healthy CA-KND
    so Stage-2 of Stitched-SSM-RLS has a strong data-driven healthy model (zero analytical plant info!).
    """
    w = model.extract_numpy_weights()
    n = w["n"]
    K = w["K"]
    x_mean = w["x_mean"]
    x_std = w["x_std"]
    psi_layers = w["psi_layers"]
    B_phys = w["B0"] * x_std[:, None]

    def f_hat(x: np.ndarray) -> np.ndarray:
        xn = (x - x_mean) / x_std
        h = xn
        for idx, (W, b) in enumerate(psi_layers):
            h = W @ h + b
            if idx < len(psi_layers) - 1:
                h = np.tanh(h)
        z = np.concatenate([xn, h])
        dz_n = K[:n, :] @ z
        return dz_n * x_std

    return f_hat, B_phys


def generate_healthy_amb_for_ssm(cfg: AMBPlantConfig, n_trajs: int = 16, seed: int = 1010) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    Xs, Us = [], []
    for i in range(n_trajs):
        q0 = rng.uniform(-0.22, 0.22, size=2)
        v0 = rng.uniform(-0.40, 0.40, size=2)
        x0 = np.concatenate([q0, v0])
        freqs = rng.uniform(0.5, 4.5, size=(3, 3))
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(3, 3))
        amps = rng.uniform(0.08, 0.18, size=(3, 3))

        def u_exc(t_now, _y, u_base, fr=freqs, ph=phases, am=amps):
            return u_base + np.sum(am * np.sin(fr * t_now + ph), axis=1)

        tel = simulate_amb(
            cfg.replace(ref_radius=float(rng.uniform(0.15, 0.30))),
            fault=None,
            seed=seed + i,
            x0_override=x0,
            t_end_override=12.0,
            u_override_fn=u_exc if i >= 4 else None,
        )
        if not tel["crashed"]:
            Xs.append(tel["y"])
            Us.append(tel["u_cmd"])
    return Xs, Us


def generate_healthy_hopf_for_ssm(cfg: HopfPlantConfig, n_trajs: int = 16, seed: int = 1000) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    Xs, Us = [], []
    for i in range(n_trajs):
        r0 = rng.uniform(0.25, 1.75)
        th0 = rng.uniform(0.0, 2.0 * np.pi)
        x0 = np.array([r0 * np.cos(th0), r0 * np.sin(th0)])
        freqs = rng.uniform(0.5, 4.0, size=(3, 3))
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(3, 3))
        amps = rng.uniform(0.15, 0.35, size=(3, 3))

        def u_exc(t_now, _y, u_base, fr=freqs, ph=phases, am=amps):
            return u_base + np.sum(am * np.sin(fr * t_now + ph), axis=1)

        tel = simulate_hopf(
            cfg.replace(demand_fraction_of_healthy_ams=float(rng.uniform(0.45, 0.72))),
            fault=None,
            seed=seed + i,
            x0_override=x0,
            t_end_override=20.0,
            u_override_fn=u_exc if i >= 4 else None,
        )
        Xs.append(tel["y"])
        Us.append(tel["u_cmd"])
    return Xs, Us


def benchmark_step_us(step_fn, y_sample, x_ref, v_base, u_base, dt: float, n_steps: int = 3000) -> float:
    for k in range(100):
        step_fn(k * dt, dt, y_sample, x_ref, v_base, u_base)
    t0 = time.perf_counter()
    for k in range(n_steps):
        step_fn((100 + k) * dt, dt, y_sample, x_ref, v_base, u_base)
    return ((time.perf_counter() - t0) / n_steps) * 1e6


def aggregate_metrics(runs: list[dict]) -> dict:
    """Aggregate list of per-seed metric dicts into mean/std/rates."""
    keys_num = [
        "rms_post", "peak_post", "energy_post", "energy_pre", "mean_power_post",
        "peak_power_post", "tv_post", "tv_rate_post", "sat_frac_post",
    ]
    out: dict = {}
    for k in keys_num:
        vals = [r[k] for r in runs if r[k] is not None]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))

    # Optional keys
    for k in ["det_latency_s", "recovery_time_s", "alpha_mae_post", "max_rotor_r"]:
        vals = [r[k] for r in runs if k in r and r[k] is not None]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else None
        out[f"{k}_std"] = float(np.std(vals)) if vals else None
        if k in ("det_latency_s", "recovery_time_s"):
            out[f"{k}_rate"] = float(len(vals) / len(runs))

    out["fa_rate"] = float(np.mean([int(r["false_alarm"]) for r in runs]))
    iso_vals = [int(r["isolated"]) for r in runs if r["isolated"] is not None]
    out["iso_rate"] = float(np.mean(iso_vals)) if iso_vals else None
    if "crashed" in runs[0]:
        out["crash_rate"] = float(np.mean([int(r["crashed"]) for r in runs]))
    return out


def main() -> None:
    root = init_project_root()
    runs_dir = anchor.paths.from_root("runs", "iter10_sota_benchmarks")
    runs_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load verified SCAKD healthy-only checkpoints
    hopf_ckpt = sorted(root.glob("runs/iter02_scakd_hopf/0000_train_models/*/artifacts/koopman.pt"))[-1]
    amb_ckpt = sorted(root.glob("runs/iter04_amb_generalization/0000_train_amb_koopman/*/artifacts/amb_koopman.pt"))[-1]

    mcfg_h = KoopmanModelConfig(state_dim=2, n_actuators=3, lift_dim=10, hidden_dim=64, n_hidden=2, state_dependent_g=True, use_quadratic_u=False)
    hopf_model = ControlAffineKoopman(mcfg_h)
    hopf_model.load_state_dict(torch.load(hopf_ckpt, map_location="cpu", weights_only=True), strict=False)
    hopf_model.eval()

    mcfg_a = KoopmanModelConfig(state_dim=4, n_actuators=3, lift_dim=14, hidden_dim=80, n_hidden=2, state_dependent_g=True, use_quadratic_u=False)
    amb_model = ControlAffineKoopman(mcfg_a)
    amb_model.load_state_dict(torch.load(amb_ckpt, map_location="cpu", weights_only=True), strict=False)
    amb_model.eval()

    # Standard benchmark plant & SCAKD configs (exact Iter 9 production settings)
    pcfg_h = HopfPlantConfig(
        demand_fraction_of_healthy_ams=0.65, kp=4.0, ki=2.5,
        meas_noise_std=0.015, proc_noise_std=0.005, t_end=60.0,
    )
    scfg_h = SyncFlowConfig(
        observer_gain_L=10.0, gamma_alpha=2.5, gamma_w=14.0, sigma_w=0.015, alpha_min=0.05,
        use_disturbance_observer=True, use_ams_homotopy=True, ams_homotopy_margin=0.98,
        diag_alpha_threshold=0.88, diag_persist=20,
    )

    pcfg_a = AMBPlantConfig(
        dt=0.005, t_end=32.0, kappa=1.4, c_damp=0.20, u_max=0.90, r_touchdown=0.65,
        ref_radius=0.28, ref_freq=1.8, gravity_load=[0.0, -0.45], kp=15.0, kd=6.0, ki=5.0,
        meas_noise_std=0.006, proc_noise_std=0.003,
    )
    scfg_a = SyncFlowConfig(
        observer_gain_L=14.0, gamma_alpha=2.8, gamma_w=18.0, sigma_w=0.02, alpha_min=0.05,
        use_disturbance_observer=True, pullback_reg=1e-4, use_ams_homotopy=True, ams_homotopy_margin=0.98,
        diag_alpha_threshold=0.88, diag_persist=25,
    )

    with ledger.ExperimentManager(runs_dir=runs_dir) as manager:
        run = manager.create_run(pcfg_h, name="iter10_sota_benchmark_suite", tags=["iter10", "sota", "benchmark"], auto_snapshot=False)
        log = Logger(
            run_id=run.run_id, module="iter10",
            sinks=[ConsoleSink(min_level=Level.INFO), FileSink(path=run.logs_path(), min_level=Level.DEBUG), FileSink(path=run.metrics_path(), min_level=Level.INFO)],
        )
        run.attach_logger(log)

        # ---- Train fair Stage-1 Discrete SSMs for Stitched SOTA on GPU (~5s total) ----
        log.info(f"Training Stage-1 DiscreteBaselineSSM for Stitched SOTA on {device}...")
        Xh_ssm, Uh_ssm = generate_healthy_hopf_for_ssm(pcfg_h, n_trajs=16, seed=1000)
        ssm_hopf = train_discrete_ssm(Xh_ssm, Uh_ssm, device=device, epochs=60, hidden=64).cpu()
        Xa_ssm, Ua_ssm = generate_healthy_amb_for_ssm(pcfg_a, n_trajs=16, seed=1010)
        ssm_amb = train_discrete_ssm(Xa_ssm, Ua_ssm, device=device, epochs=60, hidden=64).cpu()

        # Calibrate CUSUM thresholds on independent healthy calibration rollouts (target 0% healthy FA)
        cal_h = simulate_hopf(pcfg_h, fault=None, seed=777)
        cusum_h = calibrate_ssm_cusum(ssm_hopf.extract_numpy_weights(), cal_h["y"], cal_h["u_cmd"], warmup=100, k_sigma=2.2, safety_mult=1.45)
        cal_a = simulate_amb(pcfg_a, fault=None, seed=778)
        cusum_a = calibrate_ssm_cusum(ssm_amb.extract_numpy_weights(), cal_a["y"], cal_a["u_cmd"], warmup=120, k_sigma=2.2, safety_mult=1.45)
        log.info(f"Calibrated Stitched CUSUM | Hopf: k={cusum_h['drift_k']:.4f}, h={cusum_h['thr_h']:.4f} | "
                 f"AMB: k={cusum_a['drift_k']:.4f}, h={cusum_a['thr_h']:.4f}")

        f_hat_h, B_hat_h = make_learned_drift_and_B(hopf_model)
        f_hat_a, B_hat_a = make_learned_drift_and_B(amb_model)
        B_true_h = build_effectiveness_matrix(pcfg_h.angles_deg)
        B_true_a = 2.0 * pcfg_a.kappa * build_effectiveness_matrix(pcfg_a.angles_deg)

        methods = ["Blind", "DOB_SMC", "Stitched_SSM_RLS", "SCAKD", "EKF_RPI", "Oracle_RPI"]
        N_SEEDS = 5

        # =====================================================================
        # PART 1: PLANT 1 (2D HOPF + PI) EXTENSIVE SOTA BENCHMARK
        # =====================================================================
        hopf_scenarios = [
            ("healthy",           None, 0.0, 25.0),
            ("step_dist_no_fault", None, 0.35, 25.0),
            ("step_fault_0.35",   FaultConfig(t_fault=25.0, ramp_time=0.0,  degrade_channels=[0], target_alphas=[0.35]), 0.0, 30.0),
            ("ramp_0.55",         FaultConfig(t_fault=25.0, ramp_time=15.0, degrade_channels=[0], target_alphas=[0.55]), 0.0, 42.0),
            ("ramp_0.35",         FaultConfig(t_fault=25.0, ramp_time=15.0, degrade_channels=[0], target_alphas=[0.35]), 0.0, 42.0),
            ("ramp_0.20",         FaultConfig(t_fault=25.0, ramp_time=15.0, degrade_channels=[0], target_alphas=[0.20]), 0.0, 42.0),
        ]

        hopf_results: dict[str, dict[str, dict]] = {}
        log.info("=== PART 1: 2D Hopf+PI Head-to-Head SOTA Benchmark (5 seeds/scenario) ===")
        for sc_name, fault_cfg, dist_amp, post_start in hopf_scenarios:
            p_run = pcfg_h.replace(dist_amp=dist_amp, dist_onset=15.0)
            alpha_fn, _ = build_alpha_schedule(3, fault_cfg)
            hopf_results[sc_name] = {}
            per_method_runs = {m: [] for m in methods}

            for s in range(N_SEEDS):
                seed = 10100 + s
                for m_name in methods:
                    ctrl = None
                    hook = None
                    if m_name == "DOB_SMC":
                        ctrl = DOBSmcController("hopf", p_run)
                        hook = ctrl.step
                    elif m_name == "Stitched_SSM_RLS":
                        ctrl = StitchedSSMRLSRPIController(ssm_hopf, cusum_h, B_hat_h, f_hat_h, p_run.u_max, p_run.dt)
                        hook = ctrl.step
                    elif m_name == "SCAKD":
                        ctrl = SingularSCAKDController(hopf_model, scfg_h, u_max=p_run.u_max, enable_correction=True)
                        hook = ctrl.step
                    elif m_name == "EKF_RPI":
                        ctrl = AnalyticalEKFRPIController("hopf", p_run, diag_alpha_threshold=0.88, diag_persist=20)
                        hook = ctrl.step
                    elif m_name == "Oracle_RPI":
                        ctrl = OracleExactRPIController(B_true_h, alpha_fn, p_run.u_max)
                        hook = ctrl.step

                    tel = simulate_hopf(p_run, fault=fault_cfg, seed=seed, control_hook=hook)
                    met = compute_audit_metrics(
                        tel, "hopf",
                        fault_time=(fault_cfg.t_fault if fault_cfg is not None else None),
                        post_start=post_start,
                        u_max=p_run.u_max,
                        controller=ctrl,
                        degraded_channel=0 if fault_cfg is not None else None,
                        recovery_tol=0.055,
                    )
                    per_method_runs[m_name].append(met)

            log.info(f"\n--- Hopf Scenario: {sc_name} ---")
            for m_name in methods:
                agg = aggregate_metrics(per_method_runs[m_name])
                hopf_results[sc_name][m_name] = agg
                lat_s = f"{agg['det_latency_s_mean']:.2f}s" if agg["det_latency_s_mean"] is not None else "N/A  "
                iso_s = f"{agg['iso_rate']*100:3.0f}%" if agg["iso_rate"] is not None else "N/A "
                amae_s = f"{agg['alpha_mae_post_mean']:.3f}" if agg["alpha_mae_post_mean"] is not None else "N/A  "
                log.info(
                    f"  {m_name:16s} | RMS={agg['rms_post_mean']:.4f} | Peak={agg['peak_post_mean']:.4f} | "
                    f"Lat={lat_s} | Iso={iso_s} | FA={agg['fa_rate']*100:3.0f}% | "
                    f"aMAE={amae_s} | E_u={agg['energy_post_mean']:6.2f} | TV={agg['tv_post_mean']:6.1f} | Sat={agg['sat_frac_post_mean']*100:4.1f}%"
                )

        # =====================================================================
        # PART 2: PLANT 2 (4D NONLINEAR UNSTABLE AMB) EXTENSIVE SOTA BENCHMARK
        # =====================================================================
        amb_scenarios = [
            ("healthy",           None, 0.0, 12.0),
            ("step_dist_no_fault", None, 0.35, 14.0),
            ("step_fault_0.35",   FaultConfig(t_fault=10.0, ramp_time=0.0, degrade_channels=[0], target_alphas=[0.35]), 0.0, 14.0),
            ("ramp_0.35",         FaultConfig(t_fault=10.0, ramp_time=8.0, degrade_channels=[0], target_alphas=[0.35]), 0.0, 20.0),
            ("ramp_0.20_crash",   FaultConfig(t_fault=10.0, ramp_time=8.0, degrade_channels=[0], target_alphas=[0.20]), 0.0, 20.0),
        ]

        amb_results: dict[str, dict[str, dict]] = {}
        amb_crash_traces: dict[str, dict] = {}
        log.info("\n=== PART 2: 4D Nonlinear Unstable AMB Head-to-Head SOTA Benchmark (5 seeds/scenario) ===")
        for sc_name, fault_cfg, dist_amp, post_start in amb_scenarios:
            p_run = pcfg_a.replace(dist_amp=dist_amp, dist_onset=12.0)
            alpha_fn, _ = build_alpha_schedule(3, fault_cfg)
            amb_results[sc_name] = {}
            per_method_runs = {m: [] for m in methods}

            for s in range(N_SEEDS):
                seed = 10200 + s
                for m_name in methods:
                    ctrl = None
                    hook = None
                    if m_name == "DOB_SMC":
                        ctrl = DOBSmcController("amb", p_run)
                        hook = ctrl.step
                    elif m_name == "Stitched_SSM_RLS":
                        ctrl = StitchedSSMRLSRPIController(ssm_amb, cusum_a, B_hat_a, f_hat_a, p_run.u_max, p_run.dt, rls_forgetting=0.995, filt_alpha=15.0)
                        hook = ctrl.step
                    elif m_name == "SCAKD":
                        ctrl = SingularSCAKDController(amb_model, scfg_a, u_max=p_run.u_max, enable_correction=True)
                        hook = ctrl.step
                    elif m_name == "EKF_RPI":
                        ctrl = AnalyticalEKFRPIController("amb", p_run, diag_alpha_threshold=0.88, diag_persist=25)
                        hook = ctrl.step
                    elif m_name == "Oracle_RPI":
                        ctrl = OracleExactRPIController(B_true_a, alpha_fn, p_run.u_max)
                        hook = ctrl.step

                    tel = simulate_amb(p_run, fault=fault_cfg, seed=seed, control_hook=hook)
                    if sc_name == "ramp_0.20_crash" and s == 0:
                        amb_crash_traces[m_name] = {
                            "t": tel["t"],
                            "rotor_r": tel["rotor_r"],
                            "u_norm": np.linalg.norm(tel["u_cmd"], axis=1),
                            "crashed": tel["crashed"],
                        }
                    met = compute_audit_metrics(
                        tel, "amb",
                        fault_time=(fault_cfg.t_fault if fault_cfg is not None else None),
                        post_start=post_start,
                        u_max=p_run.u_max,
                        controller=ctrl,
                        degraded_channel=0 if fault_cfg is not None else None,
                        recovery_tol=0.06,
                    )
                    per_method_runs[m_name].append(met)

            log.info(f"\n--- AMB Scenario: {sc_name} ---")
            for m_name in methods:
                agg = aggregate_metrics(per_method_runs[m_name])
                amb_results[sc_name][m_name] = agg
                lat_s = f"{agg['det_latency_s_mean']:.2f}s" if agg["det_latency_s_mean"] is not None else "N/A  "
                iso_s = f"{agg['iso_rate']*100:3.0f}%" if agg["iso_rate"] is not None else "N/A "
                log.info(
                    f"  {m_name:16s} | Crash={agg['crash_rate']*100:3.0f}% | r_max={agg['max_rotor_r_mean']:.3f} | "
                    f"RMS={agg['rms_post_mean']:.4f} | Lat={lat_s} | Iso={iso_s} | FA={agg['fa_rate']*100:3.0f}% | "
                    f"E_u={agg['energy_post_mean']:5.2f} | TV={agg['tv_post_mean']:6.1f}"
                )

        # =====================================================================
        # PART 3: COMPUTE LATENCY & MEMORY FOOTPRINT BENCHMARK (CPU-ONLY)
        # =====================================================================
        y_h, xr_h, vb_h, ub_h = np.array([1.2, 0.0]), np.array([1.2, 0.0]), np.array([1.0, 0.0]), np.array([0.5, -0.25, -0.25])
        y_a, xr_a, vb_a, ub_a = np.array([0.2, 0.1, 0.0, 0.3]), np.zeros(4), np.array([0.5, 0.2]), np.array([0.2, -0.1, -0.1])

        def _measure_all(plant_type: str):
            if plant_type == "hopf":
                y, xr, vb, ub, dt = y_h, xr_h, vb_h, ub_h, pcfg_h.dt
                dob = DOBSmcController("hopf", pcfg_h)
                sti = StitchedSSMRLSRPIController(ssm_hopf, cusum_h, B_hat_h, f_hat_h, pcfg_h.u_max, dt)
                sti.reconfig_active = True  # measure full worst-case active latency!
                sca = SingularSCAKDController(hopf_model, scfg_h, u_max=pcfg_h.u_max)
                ekf = AnalyticalEKFRPIController("hopf", pcfg_h)
                p_ssm = ssm_hopf.count_parameters()
                p_sca = hopf_model.count_parameters()
                p_sti = p_ssm + p_sca  # Stage 1 SSM + Stage 2 learned model
            else:
                y, xr, vb, ub, dt = y_a, xr_a, vb_a, ub_a, pcfg_a.dt
                dob = DOBSmcController("amb", pcfg_a)
                sti = StitchedSSMRLSRPIController(ssm_amb, cusum_a, B_hat_a, f_hat_a, pcfg_a.u_max, dt)
                sti.reconfig_active = True
                sca = SingularSCAKDController(amb_model, scfg_a, u_max=pcfg_a.u_max)
                ekf = AnalyticalEKFRPIController("amb", pcfg_a)
                p_ssm = ssm_amb.count_parameters()
                p_sca = amb_model.count_parameters()
                p_sti = p_ssm + p_sca
            return {
                "DOB_SMC":          {"us_per_step": benchmark_step_us(dob.step, y, xr, vb, ub, dt), "params": 0,     "kb_fp32": 0.0,               "needs_analytical_eqs": True},
                "Stitched_SSM_RLS": {"us_per_step": benchmark_step_us(sti.step, y, xr, vb, ub, dt), "params": p_sti, "kb_fp32": p_sti * 4 / 1024,  "needs_analytical_eqs": False},
                "SCAKD":            {"us_per_step": benchmark_step_us(sca.step, y, xr, vb, ub, dt), "params": p_sca, "kb_fp32": p_sca * 4 / 1024,  "needs_analytical_eqs": False},
                "EKF_RPI":          {"us_per_step": benchmark_step_us(ekf.step, y, xr, vb, ub, dt), "params": 0,     "kb_fp32": 0.0,               "needs_analytical_eqs": True},
            }

        footprint = {"hopf": _measure_all("hopf"), "amb": _measure_all("amb")}
        log.info("\n=== PART 3: CPU Online Latency & Memory Footprint ===")
        for pt in ("hopf", "amb"):
            log.info(f"  Plant: {pt.upper()}")
            for m_name, fp in footprint[pt].items():
                log.info(f"    {m_name:16s}: {fp['us_per_step']:6.1f} us/step | {fp['params']:6d} params ({fp['kb_fp32']:5.1f} KB) | analytical_eqs={fp['needs_analytical_eqs']}")

        summary = {"hopf": hopf_results, "amb": amb_results, "footprint": footprint}
        with open(runs_dir / "iter10_sota_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        # =====================================================================
        # PUBLICATION-GRADE 6-PANEL BENCHMARK FIGURE
        # =====================================================================
        colors = {
            "Blind": "#7f7f7f",
            "DOB_SMC": "#d62728",
            "Stitched_SSM_RLS": "#ff7f0e",
            "SCAKD": "#2ca02c",
            "EKF_RPI": "#1f77b4",
            "Oracle_RPI": "#111111",
        }
        labels = {
            "Blind": "Blind",
            "DOB_SMC": "DOB-SMC\n(Non-Iso)",
            "Stitched_SSM_RLS": "Stitched\nSSM+RLS",
            "SCAKD": "SCAKD\n(Ours)",
            "EKF_RPI": "EKF-RPI\n(Exact Eqs)",
            "Oracle_RPI": "Oracle\nRPI",
        }

        fig, axs = plt.subplots(2, 3, figsize=(17, 10))
        x_m = np.arange(len(methods))

        # (a) Hopf Post-Fault RMS Tracking Error across Step & Ramp Faults
        w = 0.25
        for idx, (sc_k, sc_l, hatch) in enumerate([
            ("step_fault_0.35", r"Step $\alpha_1=0.35$", ""),
            ("ramp_0.35", r"Ramp $\alpha_1=0.35$", "//"),
            ("ramp_0.20", r"Ramp $\alpha_1=0.20$", ".."),
        ]):
            vals = [hopf_results[sc_k][m]["rms_post_mean"] for m in methods]
            axs[0, 0].bar(x_m + (idx - 1) * w, vals, w, label=sc_l, hatch=hatch, alpha=0.88, edgecolor="black", linewidth=0.5)
        axs[0, 0].set_xticks(x_m); axs[0, 0].set_xticklabels([labels[m] for m in methods], fontsize=8)
        axs[0, 0].set_ylabel("Post-fault RMS tracking error")
        axs[0, 0].set_title("(a) Hopf+PI Compensation Accuracy")
        axs[0, 0].legend(fontsize=8); axs[0, 0].grid(True, alpha=0.35, axis="y")

        # (b) Hopf Control Energy Spent vs Smoothness (TV) at ramp_0.35 & step_fault_0.35
        e_vals = [hopf_results["ramp_0.35"][m]["energy_post_mean"] for m in methods]
        tv_vals = [hopf_results["ramp_0.35"][m]["tv_post_mean"] for m in methods]
        ax_b = axs[0, 1]
        bars_e = ax_b.bar(x_m - 0.18, e_vals, 0.35, color=[colors[m] for m in methods], alpha=0.85, label=r"Energy $E_u = \int \|u\|^2 dt$")
        ax_b.set_ylabel(r"Post-fault Control Energy $E_u$", color="black")
        ax_b2 = ax_b.twinx()
        ax_b2.plot(x_m + 0.18, tv_vals, "k--D", lw=1.8, ms=6, label=r"Chattering $\mathrm{TV}(u)$")
        ax_b2.set_ylabel(r"Control Total Variation $\mathrm{TV}(u)$", color="black")
        ax_b.set_xticks(x_m); ax_b.set_xticklabels([labels[m] for m in methods], fontsize=8)
        ax_b.set_title(r"(b) Hopf+PI Control Energy & Chattering ($\alpha_1=0.35$)")
        ax_b.grid(True, alpha=0.35, axis="y")
        lines1, lbls1 = ax_b.get_legend_handles_labels()
        lines2, lbls2 = ax_b2.get_legend_handles_labels()
        ax_b.legend(lines1 + lines2, lbls1 + lbls2, fontsize=7.5, loc="upper right")

        # (c) Detection Latency & Confounder False-Alarm Rate (Detectors Only)
        det_methods = ["Stitched_SSM_RLS", "SCAKD", "EKF_RPI"]
        xd = np.arange(len(det_methods))
        lat_step = [hopf_results["step_fault_0.35"][m]["det_latency_s_mean"] or 0.0 for m in det_methods]
        lat_ramp = [hopf_results["ramp_0.35"][m]["det_latency_s_mean"] or 0.0 for m in det_methods]
        fa_conf = [hopf_results["step_dist_no_fault"][m]["fa_rate"] * 100.0 for m in det_methods]
        axs[0, 2].bar(xd - 0.22, lat_step, 0.22, color="steelblue", label="Step Fault Latency (s)")
        axs[0, 2].bar(xd,        lat_ramp, 0.22, color="seagreen",  label="Ramp Fault Latency (s)")
        ax_c2 = axs[0, 2].twinx()
        ax_c2.bar(xd + 0.22, fa_conf, 0.22, color="crimson", alpha=0.75, label="Step-Load Confounder FA (%)")
        ax_c2.set_ylim(0, 115); ax_c2.set_ylabel("Confounder False-Alarm Rate (%)")
        axs[0, 2].set_xticks(xd); axs[0, 2].set_xticklabels([labels[m] for m in det_methods], fontsize=8.5)
        axs[0, 2].set_ylabel("Detection Latency (s)")
        axs[0, 2].set_title("(c) Hopf Detection Latency vs. Confounder FA")
        axs[0, 2].grid(True, alpha=0.35, axis="y")
        l1, lb1 = axs[0, 2].get_legend_handles_labels()
        l2, lb2 = ax_c2.get_legend_handles_labels()
        axs[0, 2].legend(l1 + l2, lb1 + lb2, fontsize=7.5, loc="upper right")

        # (d) 4D AMB Crash Rate & Post-Fault RMS at alpha_1=0.20 (Crash Regime)
        rms_amb_20 = [amb_results["ramp_0.20_crash"][m]["rms_post_mean"] for m in methods]
        cr_amb_20 = [amb_results["ramp_0.20_crash"][m]["crash_rate"] * 100.0 for m in methods]
        bars_a = axs[1, 0].bar(x_m, rms_amb_20, color=[colors[m] for m in methods], alpha=0.88)
        for b, cr, r_v in zip(bars_a, cr_amb_20, rms_amb_20):
            tag = f"{cr:.0f}%\ncrash" if cr > 0 else "0% crash"
            axs[1, 0].text(b.get_x() + b.get_width() / 2, r_v + 0.015, tag, ha="center", va="bottom",
                           fontsize=7.5, fontweight="bold", color=("crimson" if cr > 0 else "darkgreen"))
        axs[1, 0].set_xticks(x_m); axs[1, 0].set_xticklabels([labels[m] for m in methods], fontsize=8)
        axs[1, 0].set_ylabel("Post-ramp RMS rotor error")
        axs[1, 0].set_ylim(0, max(rms_amb_20) * 1.28)
        axs[1, 0].set_title(r"(d) 4D AMB Crash Regime ($\alpha_1=0.20$, 5 Seeds)")
        axs[1, 0].grid(True, alpha=0.35, axis="y")

        # (e) 4D AMB Time-Domain Rotor Radius r(t) in Crash Regime (seed 0)
        for m_name in methods:
            tr = amb_crash_traces[m_name]
            lw = 2.4 if m_name in ("SCAKD", "EKF_RPI") else 1.5
            ls = "--" if m_name in ("Blind", "Oracle_RPI") else "-"
            axs[1, 1].plot(tr["t"], tr["rotor_r"], ls=ls, lw=lw, color=colors[m_name], label=m_name)
        axs[1, 1].axhline(pcfg_a.r_touchdown, color="black", ls=":", lw=1.6, label=r"Backup wall $r_{\mathrm{crash}}=0.65$")
        axs[1, 1].axvline(10.0, color="gray", ls="--", lw=1.0)
        axs[1, 1].set_xlabel("Time $t$ (s)"); axs[1, 1].set_ylabel(r"Rotor radial displacement $\|q(t)\|$")
        axs[1, 1].set_title(r"(e) 4D AMB Rotor Trajectory ($\alpha_1 \to 0.20$)")
        axs[1, 1].legend(fontsize=7.5, ncol=2, loc="upper left"); axs[1, 1].grid(True, alpha=0.35)

        # (f) 4D AMB Control Energy & Chattering at alpha_1=0.35 (all survive, clean effort compare)
        e_amb = [amb_results["ramp_0.35"][m]["energy_post_mean"] for m in methods]
        tv_amb = [amb_results["ramp_0.35"][m]["tv_post_mean"] for m in methods]
        ax_f = axs[1, 2]
        ax_f.bar(x_m - 0.18, e_amb, 0.35, color=[colors[m] for m in methods], alpha=0.85, label=r"Energy $E_u$")
        ax_f.set_ylabel(r"Post-fault Control Energy $E_u$")
        ax_f2 = ax_f.twinx()
        ax_f2.plot(x_m + 0.18, tv_amb, "k--D", lw=1.8, ms=6, label=r"Chattering $\mathrm{TV}(u)$")
        ax_f2.set_ylabel(r"Control Total Variation $\mathrm{TV}(u)$")
        ax_f.set_xticks(x_m); ax_f.set_xticklabels([labels[m] for m in methods], fontsize=8)
        ax_f.set_title(r"(f) 4D AMB Control Energy & Chattering ($\alpha_1=0.35$)")
        ax_f.grid(True, alpha=0.35, axis="y")
        lf1, lbf1 = ax_f.get_legend_handles_labels()
        lf2, lbf2 = ax_f2.get_legend_handles_labels()
        ax_f.legend(lf1 + lf2, lbf1 + lbf2, fontsize=7.5, loc="upper right")

        fig.suptitle("Iteration 10: Extensive Head-to-Head SOTA Benchmark (Hopf+PI & 4D Nonlinear Unstable AMB)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(ledger.paths.artifacts_dir(run.run_dir) / "iter10_sota_benchmarks.png", dpi=200)
        fig.savefig(root / "reports" / "figures" / "iter10_sota_benchmarks.png", dpi=200)
        plt.close(fig)

        run.mark_complete()
        log.close()
        print("Iteration 10 complete!")


if __name__ == "__main__":
    main()
