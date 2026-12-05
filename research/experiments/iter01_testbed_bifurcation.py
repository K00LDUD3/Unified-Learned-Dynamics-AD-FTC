"""R&D Iteration 1: Realistic Masked-Fault NLD Testbed & Bifurcation Characterization.

Goals:
1. Verify Theorem 1 (Dyad-Rank Passive Identifiability) for collinear (002) vs
   partially redundant (3-actuator Mercedes-Benz frame) vs 4-pole symmetric geometries.
2. Characterize the exact Floquet multiplier spectrum & nonsmooth AMS-boundary
   grazing bifurcation of the closed-loop Hopf+PI system as alpha_1 degrades from
   1.0 -> 0.15, comparing:
     - Blind nominal allocation (B^+)
     - Oracle reallocated vector-field-invariant pullback ((B D(alpha))^+)
3. Demonstrate that in the realistic noisy PI-masked regime, naive tracking error
   is masked until late / near saturation, fixing the fatal noiseless artifact from misc/004.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import exprim.anchor as anchor
import exprim.ledger as ledger
from exprim.echo.logger import Logger
from exprim.echo.sinks import ConsoleSink, FileSink
from exprim.echo.event import Level

from scakd.config import ExperimentConfig, FaultConfig, HopfPlantConfig, init_project_root, validate_or_raise
from scakd.geometry import (
    ams_inradius,
    ams_vertices_2d,
    build_effectiveness_matrix,
    compute_floquet_multipliers_hopf,
    dyad_identifiability_metrics,
)
from scakd.plants import simulate_hopf, solve_hopf_reference_radius


def main() -> None:
    root = init_project_root()
    runs_dir = anchor.paths.from_root("runs", "iter01_testbed_bifurcation")
    runs_dir.mkdir(parents=True, exist_ok=True)

    cfg = ExperimentConfig(
        name="iter01_testbed_bifurcation",
        seed=42,
        plant=HopfPlantConfig(
            demand_fraction_of_healthy_ams=0.65,
            kp=4.0,
            ki=2.5,
            meas_noise_std=0.015,
            proc_noise_std=0.005,
        ),
        fault=FaultConfig(t_fault=25.0, ramp_time=15.0, degrade_channels=[0], target_alphas=[0.25]),
    )
    validate_or_raise(cfg)

    with ledger.ExperimentManager(runs_dir=runs_dir) as manager:
        run = manager.create_run(cfg, name="iter01_nld_characterization", tags=["iter01", "nld", "floquet"], auto_snapshot=False)
        logger = Logger(
            run_id=run.run_id,
            module="iter01",
            sinks=[
                ConsoleSink(min_level=Level.INFO),
                FileSink(path=run.logs_path(), min_level=Level.DEBUG),
                FileSink(path=run.metrics_path(), min_level=Level.INFO),
            ],
        )
        run.attach_logger(logger)

        # 1. Theorem 1 verification across actuator geometries
        B_collinear = np.array([[1.0, 1.0]])
        B_3sym = build_effectiveness_matrix([0.0, 120.0, 240.0])
        B_4sym = build_effectiveness_matrix([0.0, 90.0, 180.0, 270.0])
        B_4asym = build_effectiveness_matrix([0.0, 40.0, 135.0, 250.0])

        id_results = {
            "collinear_1d_2act": dyad_identifiability_metrics(B_collinear),
            "mercedes_2d_3act": dyad_identifiability_metrics(B_3sym),
            "cross_2d_4act_bipolar": dyad_identifiability_metrics(B_4sym),
            "asym_2d_4act_bipolar": dyad_identifiability_metrics(B_4asym),
        }
        logger.info("Theorem 1 Dyad-Rank Identifiability:")
        for k, v in id_results.items():
            logger.info(f"  {k:24s}: rank={v['dyad_rank']}/{v['m']} (sym_dim={v['sym_dim']}) identifiable={v['passively_identifiable']} cond={v['condition_number']:.2f}")

        # 2. Floquet Bifurcation Sweep across alpha_1 in [1.0, ..., 0.10]
        R = solve_hopf_reference_radius(cfg.plant)
        v_ff_mag = abs((R**2 - cfg.plant.mu) * R)
        logger.info(f"Hopf R={R:.4f}, ||v_ff||={v_ff_mag:.4f}, healthy AMS inradius={ams_inradius(B_3sym, np.ones(3), 1.0):.4f}")

        alphas = np.linspace(1.0, 0.10, 19)
        sweep_blind = []
        sweep_oracle = []

        for step_idx, a1 in enumerate(alphas):
            alpha_vec = np.array([a1, 1.0, 1.0])
            B_eff = B_3sym * alpha_vec.reshape(1, -1)
            B_eff_pinv = np.linalg.pinv(B_eff)

            res_b = compute_floquet_multipliers_hopf(
                cfg.plant.mu, cfg.plant.omega, R, cfg.plant.ref_freq,
                cfg.plant.kp, cfg.plant.ki, B_3sym, alpha_vec, cfg.plant.u_max,
                allocator_fn=None,
            )
            res_o = compute_floquet_multipliers_hopf(
                cfg.plant.mu, cfg.plant.omega, R, cfg.plant.ref_freq,
                cfg.plant.kp, cfg.plant.ki, B_3sym, alpha_vec, cfg.plant.u_max,
                allocator_fn=lambda v_cmd, _ub, P=B_eff_pinv: P @ v_cmd,
            )
            inrad = ams_inradius(B_3sym, alpha_vec, cfg.plant.u_max)
            sweep_blind.append({
                "alpha1": float(a1),
                "ams_inradius": inrad,
                "phys_feasible": bool(v_ff_mag < inrad),
                "max_floquet_mod": res_b["max_floquet_modulus"],
                "max_floquet_exp": res_b["max_floquet_exponent"],
                "sat_frac": res_b["saturation_fraction"],
                "max_margin": res_b["max_authority_margin"],
                "rms_err": res_b["rms_tracking_error"],
            })
            sweep_oracle.append({
                "alpha1": float(a1),
                "ams_inradius": inrad,
                "phys_feasible": bool(v_ff_mag < inrad),
                "max_floquet_mod": res_o["max_floquet_modulus"],
                "max_floquet_exp": res_o["max_floquet_exponent"],
                "sat_frac": res_o["saturation_fraction"],
                "max_margin": res_o["max_authority_margin"],
                "rms_err": res_o["rms_tracking_error"],
            })
            logger.metric("floquet/blind_mod", res_b["max_floquet_modulus"], step=step_idx)
            logger.metric("floquet/oracle_mod", res_o["max_floquet_modulus"], step=step_idx)
            logger.metric("rms_err/blind", res_b["rms_tracking_error"], step=step_idx)
            logger.metric("rms_err/oracle", res_o["rms_tracking_error"], step=step_idx)
            logger.info(
                f"alpha1={a1:.2f} | inrad={inrad:.3f} (feas={v_ff_mag<inrad}) | "
                f"Blind: |rho|={res_b['max_floquet_modulus']:.4f}, sat={res_b['saturation_fraction']:.2f}, err={res_b['rms_tracking_error']:.4f} | "
                f"Oracle: |rho|={res_o['max_floquet_modulus']:.4f}, sat={res_o['saturation_fraction']:.2f}, err={res_o['rms_tracking_error']:.4f}"
            )

        # 3. Noisy PI-masked incipient ramp simulation: verify tracking_error masking!
        tel_h = simulate_hopf(cfg.plant, fault=None, seed=cfg.seed)
        tel_d = simulate_hopf(cfg.plant, fault=cfg.fault, seed=cfg.seed + 1)

        # Compute tracking error threshold on healthy settled signal
        settle_idx = int(np.searchsorted(tel_h["t"], 10.0))
        def rolling_mean(v, w=50):
            c = np.concatenate([[0.0], np.cumsum(v)])
            out = np.empty_like(v)
            for j in range(len(v)):
                a = max(0, j - w + 1)
                out[j] = (c[j + 1] - c[a]) / (j - a + 1)
            return out

        err_h = rolling_mean(np.linalg.norm(tel_h["y"] - tel_h["x_ref"], axis=1), 50)
        err_d = rolling_mean(np.linalg.norm(tel_d["y"] - tel_d["x_ref"], axis=1), 50)
        thr_err = float(err_h[settle_idx:].mean() + 4.0 * err_h[settle_idx:].std())
        cross = np.where((tel_d["t"] >= cfg.fault.t_fault) & (err_d > thr_err))[0]
        t_track_detect = float(tel_d["t"][cross[0]]) if cross.size else None
        b_cross = np.where((tel_d["t"] >= cfg.fault.t_fault) & (tel_d["margin_base"] >= 1.0))[0]
        t_boundary = float(tel_d["t"][b_cross[0]]) if b_cross.size else None
        sat_cross = np.where((tel_d["t"] >= cfg.fault.t_fault) & (tel_d["sat_ratio"] >= 0.999))[0]
        t_sat = float(tel_d["t"][sat_cross[0]]) if sat_cross.size else None

        logger.info(
            f"Noisy PI-masked ramp (alpha1: 1.0 -> 0.25 over 15s from t=25s): "
            f"tracking_error detects at t={t_track_detect} (latency={None if t_track_detect is None else round(t_track_detect - 25.0, 2)}s), "
            f"saturation at t={t_sat}, AMS boundary (mu>=1) at t={t_boundary}"
        )

        # Save artifacts & publication-grade plot
        ad = ledger.paths.artifacts_dir(run.run_dir)
        ad.mkdir(parents=True, exist_ok=True)
        summary = {
            "identifiability": id_results,
            "R": R,
            "v_ff_mag": v_ff_mag,
            "sweep_blind": sweep_blind,
            "sweep_oracle": sweep_oracle,
            "noisy_pi_ramp": {
                "t_fault": cfg.fault.t_fault,
                "t_tracking_error_detect": t_track_detect,
                "tracking_error_latency": None if t_track_detect is None else t_track_detect - cfg.fault.t_fault,
                "t_saturation": t_sat,
                "t_ams_boundary": t_boundary,
                "healthy_track_err_thr": thr_err,
            },
        }
        with open(ad / "iter01_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        # Generate 2x2 diagnostic figure
        fig, axs = plt.subplots(2, 2, figsize=(13, 10))

        # (a) Floquet modulus vs alpha_1
        a_vals = [r["alpha1"] for r in sweep_blind]
        axs[0, 0].plot(a_vals, [r["max_floquet_mod"] for r in sweep_blind], "r-o", lw=2, label="Blind allocation ($B^+$)")
        axs[0, 0].plot(a_vals, [r["max_floquet_mod"] for r in sweep_oracle], "g-s", lw=2, label="Vector-field pullback ($(BD(\\alpha))^+$)")
        # Mark physical feasibility limit
        feas_a = [r["alpha1"] for r in sweep_blind if r["phys_feasible"]]
        if feas_a:
            axs[0, 0].axvline(min(feas_a), color="k", ls="--", alpha=0.7, label=f"Physical AMS limit ($\\alpha_1\\approx{min(feas_a):.2f}$)")
        axs[0, 0].invert_xaxis()
        axs[0, 0].set_xlabel(r"Actuator 1 effectiveness $\alpha_1$")
        axs[0, 0].set_ylabel(r"Dominant Floquet multiplier $|\rho_{\max}|$")
        axs[0, 0].set_title("(a) Floquet Multiplier Drift & Grazing Bifurcation")
        axs[0, 0].legend(fontsize=9)
        axs[0, 0].grid(True, alpha=0.4)

        # (b) RMS tracking error & saturation fraction
        axs[0, 1].plot(a_vals, [r["rms_err"] for r in sweep_blind], "r-o", lw=2, label="Blind RMS tracking error")
        axs[0, 1].plot(a_vals, [r["rms_err"] for r in sweep_oracle], "g-s", lw=2, label="Pullback RMS tracking error")
        ax2 = axs[0, 1].twinx()
        ax2.plot(a_vals, [r["sat_frac"] for r in sweep_blind], "r:", lw=1.8, label="Blind saturation frac")
        ax2.plot(a_vals, [r["sat_frac"] for r in sweep_oracle], "g:", lw=1.8, label="Pullback saturation frac")
        ax2.set_ylabel("Orbit saturation fraction")
        axs[0, 1].invert_xaxis()
        axs[0, 1].set_xlabel(r"Actuator 1 effectiveness $\alpha_1$")
        axs[0, 1].set_ylabel("RMS tracking error")
        axs[0, 1].set_title("(b) Tracking Collapse vs. Reallocated Invariance")
        axs[0, 1].legend(loc="upper left", fontsize=8)
        ax2.legend(loc="center left", fontsize=8)
        axs[0, 1].grid(True, alpha=0.4)

        # (c) AMS geometry at healthy vs alpha1=0.25
        v_h = ams_vertices_2d(B_3sym, np.ones(3), 1.0)
        v_d = ams_vertices_2d(B_3sym, np.array([0.25, 1.0, 1.0]), 1.0)
        axs[1, 0].fill(v_h[:, 0], v_h[:, 1], color="green", alpha=0.12, label="Healthy AMS ($\\alpha=[1,1,1]$)")
        axs[1, 0].plot(np.append(v_h[:, 0], v_h[0, 0]), np.append(v_h[:, 1], v_h[0, 1]), "g-", lw=2)
        axs[1, 0].fill(v_d[:, 0], v_d[:, 1], color="red", alpha=0.18, label="Degraded AMS ($\\alpha_1=0.25$)")
        axs[1, 0].plot(np.append(v_d[:, 0], v_d[0, 0]), np.append(v_d[:, 1], v_d[0, 1]), "r--", lw=2)
        th = np.linspace(0, 2 * np.pi, 200)
        axs[1, 0].plot(v_ff_mag * np.cos(th), v_ff_mag * np.sin(th), "k-", lw=2, label=f"Orbit demand ($||v_{{ff}}||={v_ff_mag:.2f}$)")
        axs[1, 0].set_aspect("equal")
        axs[1, 0].set_title("(c) AMS Zonotope Shrinkage (Physically Recoverable Regime)")
        axs[1, 0].set_xlabel("$v_1$")
        axs[1, 0].set_ylabel("$v_2$")
        axs[1, 0].legend(fontsize=8)
        axs[1, 0].grid(True, alpha=0.4)

        # (d) Noisy PI-masked ramp timeline
        axs[1, 1].plot(tel_d["t"], err_d, "b-", lw=1.5, label="Tracking error (rolling mean)")
        axs[1, 1].axhline(thr_err, color="b", ls=":", label=f"4$\\sigma$ healthy threshold ({thr_err:.3f})")
        axm = axs[1, 1].twinx()
        axm.plot(tel_d["t"], tel_d["margin_base"], "k-", alpha=0.65, lw=1.2, label=r"Authority margin $\mu(t)$")
        axm.axhline(1.0, color="r", ls="--", lw=1.5, label=r"AMS boundary ($\mu=1$)")
        axs[1, 1].axvline(cfg.fault.t_fault, color="gray", ls="--", label="Fault onset ($t=25$s)")
        if t_track_detect is not None:
            axs[1, 1].axvline(t_track_detect, color="b", ls="-.", label=f"Track err detect ({t_track_detect:.2f}s)")
        axs[1, 1].set_xlabel("Time (s)")
        axs[1, 1].set_ylabel("Rolling tracking error", color="b")
        axm.set_ylabel(r"Authority margin $\mu(t)$", color="k")
        axs[1, 1].set_title("(d) PI-Masked Ramp Fault Under Realistic Noise")
        axs[1, 1].legend(loc="upper left", fontsize=8)
        axm.legend(loc="lower left", fontsize=8)
        axs[1, 1].grid(True, alpha=0.4)

        fig.tight_layout()
        fig_path = ad / "iter01_nld_characterization.png"
        fig.savefig(fig_path, dpi=200)
        fig.savefig(root / "reports" / "figures" / "iter01_nld_characterization.png", dpi=200)
        plt.close(fig)

        run.mark_complete()
        logger.info(f"Iteration 1 complete. Artifacts in {ad}")
        logger.close()


if __name__ == "__main__":
    main()
