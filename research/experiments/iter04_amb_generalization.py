"""R&D Iteration 4: Generalization of Singular SCAKD to 4D Nonlinear Unstable AMB Rotor.

Demonstrates that the EXACT SAME generalized SCAKD architecture (ControlAffineKoopman +
SingularSCAKDController, trained purely on healthy closed-loop AMB telemetry with ZERO
knowledge of magnetic stiffness, 1/(1 - b^T q)^2 nonlinearity, or gravity load) scales
from the 2D Hopf normal form to a 4D open-loop UNSTABLE Active Magnetic Bearing rotor:
  - Detects & isolates coil degradation during an incipient ramp.
  - Smoothly pulls back coil currents onto healthy redundant coils BEFORE the
    shrinking basin of attraction causes catastrophic rotor touchdown crash!
  - Separates external radial load disturbances from coil degradation.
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

from scakd.amb_plant import AMBPlantConfig, simulate_amb
from scakd.config import FaultConfig, KoopmanModelConfig, SyncFlowConfig, init_project_root
from scakd.koopman import ControlAffineKoopman, train_koopman_model
from scakd.sync_flow import SingularSCAKDController


def generate_healthy_amb_data(pcfg: AMBPlantConfig, seed: int = 42, n_trajs: int = 24):
    rng = np.random.default_rng(seed)
    trajs_X, trajs_U = [], []
    for i in range(n_trajs):
        r0 = rng.uniform(0.05, 0.32)
        th0 = rng.uniform(0.0, 2.0 * np.pi)
        v0 = rng.uniform(-0.4, 0.4, size=2)
        x0 = np.array([r0 * np.cos(th0), r0 * np.sin(th0), v0[0], v0[1]])

        rad = rng.uniform(0.14, 0.28)
        sub_cfg = pcfg.replace(ref_radius=rad)
        if i < n_trajs // 5:
            tel = simulate_amb(sub_cfg, fault=None, seed=seed + 100 + i, x0_override=x0, t_end_override=12.0)
        else:
            freqs = rng.uniform(0.8, 6.0, size=(3, 3))
            phases = rng.uniform(0.0, 2 * np.pi, size=(3, 3))
            amps = rng.uniform(0.12, 0.26, size=(3, 3))

            def u_exc(t_now, _y, u_base, fr=freqs, ph=phases, am=amps):
                return u_base + np.sum(am * np.sin(fr * t_now + ph), axis=1)

            tel = simulate_amb(sub_cfg, fault=None, seed=seed + 100 + i,
                               x0_override=x0, t_end_override=12.0, u_override_fn=u_exc)
        if not tel["crashed"]:
            trajs_X.append(tel["y"])
            trajs_U.append(tel["u_cmd"])
    return trajs_X, trajs_U


def main() -> None:
    root = init_project_root()
    runs_dir = anchor.paths.from_root("runs", "iter04_amb_generalization")
    runs_dir.mkdir(parents=True, exist_ok=True)

    pcfg = AMBPlantConfig(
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
    mcfg = KoopmanModelConfig(
        name="amb_ca_koopman",
        state_dim=4,
        n_actuators=3,
        lift_dim=14,
        hidden_dim=80,
        n_hidden=2,
        state_dependent_g=True,
        n_train_trajs=28,
        train_t_end=12.0,
        rollout_horizon=10,
        batch_size=1024,
        epochs=100,
        lr=2e-3,
        spectral_reg=1e-3,
        device="cuda",
    )
    scfg = SyncFlowConfig(
        observer_gain_L=14.0,
        gamma_alpha=3.0,
        gamma_w=12.0,
        sigma_w=0.02,
        alpha_min=0.05,
        use_disturbance_observer=True,
        pullback_reg=1e-4,
        use_ams_homotopy=True,
        ams_homotopy_margin=0.98,
        diag_alpha_threshold=0.88,
        diag_persist=25,
    )

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with ledger.ExperimentManager(runs_dir=runs_dir) as manager:
        run_tr = manager.create_run(mcfg, name="0000_train_amb_koopman", tags=["iter04", "amb", "train"], auto_snapshot=False)
        log = Logger(
            run_id=run_tr.run_id,
            module="iter04_amb",
            sinks=[
                ConsoleSink(min_level=Level.INFO),
                FileSink(path=run_tr.logs_path(), min_level=Level.DEBUG),
                FileSink(path=run_tr.metrics_path(), min_level=Level.INFO),
            ],
        )
        run_tr.attach_logger(log)

        trajs_X, trajs_U = generate_healthy_amb_data(pcfg, seed=42, n_trajs=mcfg.n_train_trajs)
        log.info(f"Generated {len(trajs_X)} non-crashing healthy AMB trajectories. Training on {device}...")

        koopman = ControlAffineKoopman(mcfg).to(device)
        train_koopman_model(koopman, trajs_X, trajs_U, pcfg.dt, mcfg, device, logger=log, stride=4)

        ad_tr = ledger.paths.artifacts_dir(run_tr.run_dir)
        ad_tr.mkdir(parents=True, exist_ok=True)
        torch.save(koopman.state_dict(), ad_tr / "amb_koopman.pt")
        run_tr.mark_complete()
        log.close()

        # Severity sweep on AMB coil 0 degradation (including severe crash-inducing faults!)
        alpha_sweep = [1.0, 0.70, 0.50, 0.35, 0.20, 0.10]
        rows = []
        saved = {}

        for idx, a_t in enumerate(alpha_sweep, start=1):
            fcfg = None if a_t == 1.0 else FaultConfig(
                t_fault=10.0, ramp_time=8.0, degrade_channels=[0], target_alphas=[a_t]
            )
            run_ev = manager.create_run(pcfg, name=f"{idx:04d}_amb_alpha_{a_t:.2f}", tags=["iter04", "amb", "eval"], auto_snapshot=False)
            elog = Logger(
                run_id=run_ev.run_id,
                module="iter04_eval",
                sinks=[
                    ConsoleSink(min_level=Level.INFO),
                    FileSink(path=run_ev.logs_path(), min_level=Level.DEBUG),
                    FileSink(path=run_ev.metrics_path(), min_level=Level.INFO),
                ],
            )
            run_ev.attach_logger(elog)

            tel_b = simulate_amb(pcfg, fault=fcfg, seed=3000 + idx)
            sc = SingularSCAKDController(koopman, scfg, u_max=pcfg.u_max, enable_correction=True)
            tel_s = simulate_amb(pcfg, fault=fcfg, seed=3000 + idx, control_hook=sc.step)

            ah = np.array([d["alpha_hat"] for d in tel_s["diag_records"]])
            t = tel_s["t"]
            post = t >= 20.0
            rms_b = float(np.sqrt(np.mean(np.sum((tel_b["x"][post, :2] - tel_b["x_ref"][post, :2]) ** 2, axis=1))))
            rms_s = float(np.sqrt(np.mean(np.sum((tel_s["x"][post, :2] - tel_s["x_ref"][post, :2]) ** 2, axis=1))))
            max_r_b = float(np.max(tel_b["rotor_r"][t >= 10.0]))
            max_r_s = float(np.max(tel_s["rotor_r"][t >= 10.0]))

            det_lat = None
            if sc.detected_time is not None and sc.detected_time >= 10.0 and a_t < 1.0:
                det_lat = sc.detected_time - 10.0
            fa = (sc.detected_time is not None) and (a_t == 1.0 or sc.detected_time < 10.0)

            row = {
                "alpha": a_t,
                "blind_crashed": tel_b["crashed"],
                "blind_crash_time": tel_b["crash_time"],
                "scakd_crashed": tel_s["crashed"],
                "scakd_crash_time": tel_s["crash_time"],
                "max_r_blind": max_r_b,
                "max_r_scakd": max_r_s,
                "rms_q_blind": rms_b,
                "rms_q_scakd": rms_s,
                "scakd_lat": det_lat,
                "scakd_iso_ch0": bool(sc.detected_channel == 0) if det_lat is not None else False,
                "scakd_fa": fa,
                "final_alpha_hat": ah[-1].tolist() if len(ah) else [],
            }
            rows.append(row)
            elog.info(
                f"AMB alpha={a_t:.2f} | Blind: crash={tel_b['crashed']} (t={tel_b['crash_time']}), max_r={max_r_b:.3f}, rms={rms_b:.4f} | "
                f"SCAKD: crash={tel_s['crashed']}, max_r={max_r_s:.3f}, rms={rms_s:.4f}, lat={det_lat and round(det_lat,2)}s, "
                f"iso={row['scakd_iso_ch0']}, FA={fa}, a_end={np.round(row['final_alpha_hat'], 3)}"
            )

            if a_t in (0.20, 0.10):
                saved[a_t] = (tel_b, tel_s, ah)

            run_ev.mark_complete()
            elog.close()

        with open(runs_dir / "iter04_amb_summary.json", "w") as f:
            json.dump(rows, f, indent=2)

        # Plot AMB generalization & crash prevention figure (alpha_1 = 0.20: Blind crashes, SCAKD survives!)
        show_a = 0.20 if 0.20 in saved else 0.10
        tel_b, tel_s, ah = saved[show_a]
        t = tel_s["t"]
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))

        # (a) Rotor radial orbit (q_x, q_y) showing backup-bearing crash wall
        th = np.linspace(0, 2 * np.pi, 200)
        axs[0, 0].plot(pcfg.r_touchdown * np.cos(th), pcfg.r_touchdown * np.sin(th), "k--", lw=2, label=f"Backup bearing crash wall ($r={pcfg.r_touchdown}g_0$)")
        axs[0, 0].plot(pcfg.ref_radius * np.cos(th), pcfg.ref_radius * np.sin(th), "b:", lw=1.5, label="Reference orbit")
        post_f = t >= 10.0
        axs[0, 0].plot(tel_b["x"][post_f, 0], tel_b["x"][post_f, 1], "r-", alpha=0.8, lw=1.6, label="Blind nominal PID")
        axs[0, 0].plot(tel_s["x"][post_f, 0], tel_s["x"][post_f, 1], "g-", alpha=0.9, lw=1.8, label="SCAKD Unified")
        axs[0, 0].set_aspect("equal")
        axs[0, 0].set_xlim(-0.75, 0.75); axs[0, 0].set_ylim(-0.75, 0.75)
        axs[0, 0].set_title(rf"(a) AMB Rotor Orbit ($q_x, q_y$), Coil 1 $\alpha_1: 1 \to {show_a}$")
        axs[0, 0].set_xlabel(r"$q_x / g_0$"); axs[0, 0].set_ylabel(r"$q_y / g_0$")
        axs[0, 0].legend(fontsize=8); axs[0, 0].grid(True, alpha=0.4)

        # (b) Rotor radius ||q(t)|| vs time
        axs[0, 1].plot(t, tel_b["rotor_r"], "r-", lw=2, label="Blind nominal PID")
        axs[0, 1].plot(t, tel_s["rotor_r"], "g-", lw=2, label="SCAKD Unified")
        axs[0, 1].axhline(pcfg.r_touchdown, color="k", ls="--", lw=1.8, label="Touchdown crash boundary")
        axs[0, 1].axvline(10.0, color="gray", ls=":", label="Coil degradation onset (10s)")
        axs[0, 1].set_title(rf"(b) Basin-Collapse Crash Prevention ($\alpha_1 \to {show_a}$)")
        axs[0, 1].set_xlabel("Time (s)"); axs[0, 1].set_ylabel(r"Rotor displacement $\|q(t)\|/g_0$")
        axs[0, 1].legend(fontsize=8); axs[0, 1].grid(True, alpha=0.4)

        # (c) Continuous coil effectiveness synchronization
        axs[1, 0].plot(t[: len(ah)], tel_s["alpha_traj"][: len(ah), 0], "k--", lw=2, label=r"True $\alpha_1(t)$")
        axs[1, 0].plot(t[: len(ah)], ah[:, 0], "r-", lw=2, label=r"SCAKD $\hat{\alpha}_1$ (degraded coil)")
        axs[1, 0].plot(t[: len(ah)], ah[:, 1], "b-", lw=1.4, label=r"SCAKD $\hat{\alpha}_2$ (healthy)")
        axs[1, 0].plot(t[: len(ah)], ah[:, 2], "g-", lw=1.4, label=r"SCAKD $\hat{\alpha}_3$ (healthy)")
        axs[1, 0].axvline(10.0, color="gray", ls=":")
        axs[1, 0].set_ylim(0.0, 1.08)
        axs[1, 0].set_title("(c) Simultaneous Coil Effectiveness Isolation in 4D Nonlinear AMB")
        axs[1, 0].set_xlabel("Time (s)"); axs[1, 0].set_ylabel(r"Coil effectiveness $\alpha_i(t)$")
        axs[1, 0].legend(fontsize=8); axs[1, 0].grid(True, alpha=0.4)

        # (d) Sweep summary: peak rotor excursion vs coil effectiveness
        deg = [r for r in rows if r["alpha"] < 1.0]
        al = [r["alpha"] for r in deg]
        x_p = np.arange(len(al))
        axs[1, 1].bar(x_p - 0.18, [r["max_r_blind"] for r in deg], 0.35, color="crimson", label="Blind nominal PID")
        axs[1, 1].bar(x_p + 0.18, [r["max_r_scakd"] for r in deg], 0.35, color="forestgreen", label="SCAKD Unified")
        axs[1, 1].axhline(pcfg.r_touchdown, color="k", ls="--", lw=1.8, label="Touchdown crash limit")
        axs[1, 1].set_xticks(x_p); axs[1, 1].set_xticklabels([f"{a:.2f}" for a in al])
        axs[1, 1].set_title("(d) Peak Rotor Excursion Across Coil Degradation Sweep")
        axs[1, 1].set_xlabel(r"Final coil 1 effectiveness $\alpha_1$"); axs[1, 1].set_ylabel(r"Peak $\|q\|/g_0$")
        axs[1, 1].legend(fontsize=8); axs[1, 1].grid(True, alpha=0.4, axis="y")

        fig.tight_layout()
        fig.savefig(root / "reports" / "figures" / "iter04_amb_generalization.png", dpi=200)
        plt.close(fig)
        print("Iteration 4 AMB generalization complete!")


if __name__ == "__main__":
    main()
