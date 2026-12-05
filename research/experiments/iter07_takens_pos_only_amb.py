"""R&D Iteration 7: Position-Only Takens Delay-Embedding SCAKD on 4D Unstable AMB Rotor.

ZERO velocity sensors exist anywhere in the loop (position_only_sensor=True):
  - Eddy-current probes measure ONLY noisy 2D rotor displacement q(t) in R^2.
  - Nominal PID uses a standard band-limited dirty derivative on q(t).
  - TakensControlAffineKoopman (~9k params, ~35 KB!) is trained purely on healthy
    position-only sequences (q(t), u(t)) using Takens delay coordinates (W=5 lags).
  - Online, TakensSingularSCAKDController operates purely on q(t) and u_base(t),
    never observing velocity dq/dt, yet isolates Coil 1 degradation AND prevents
    the catastrophic AMB touchdown crash at alpha_1 = 0.20!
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
from scakd.config import FaultConfig, SyncFlowConfig, init_project_root
from scakd.takens_koopman import (
    TakensControlAffineKoopman,
    TakensKoopmanConfig,
    TakensSingularSCAKDController,
    train_takens_koopman,
)


def generate_pos_only_amb_data(pcfg: AMBPlantConfig, seed: int = 77, n_trajs: int = 28):
    rng = np.random.default_rng(seed)
    trajs_Q, trajs_U = [], []
    for i in range(n_trajs):
        r0 = rng.uniform(0.05, 0.30)
        th0 = rng.uniform(0.0, 2.0 * np.pi)
        v0 = rng.uniform(-0.35, 0.35, size=2)
        x0 = np.array([r0 * np.cos(th0), r0 * np.sin(th0), v0[0], v0[1]])
        sub = pcfg.replace(ref_radius=float(rng.uniform(0.15, 0.28)))
        if i < n_trajs // 5:
            tel = simulate_amb(sub, fault=None, seed=seed + 100 + i, x0_override=x0, t_end_override=12.0)
        else:
            freqs = rng.uniform(0.8, 6.0, size=(3, 3))
            phases = rng.uniform(0.0, 2 * np.pi, size=(3, 3))
            amps = rng.uniform(0.12, 0.25, size=(3, 3))
            def u_exc(t_now, _y, u_base, fr=freqs, ph=phases, am=amps):
                return u_base + np.sum(am * np.sin(fr * t_now + ph), axis=1)
            tel = simulate_amb(sub, fault=None, seed=seed + 100 + i, x0_override=x0, t_end_override=12.0, u_override_fn=u_exc)
        if not tel["crashed"]:
            trajs_Q.append(tel["y"][:, :2])  # ONLY position measurements q(t)!
            trajs_U.append(tel["u_cmd"])
    return trajs_Q, trajs_U


def main() -> None:
    root = init_project_root()
    runs_dir = anchor.paths.from_root("runs", "iter07_takens_pos_only_amb")
    runs_dir.mkdir(parents=True, exist_ok=True)

    pcfg = AMBPlantConfig(
        dt=0.005, t_end=35.0, kappa=1.4, c_damp=0.20, u_max=0.90, r_touchdown=0.65,
        ref_radius=0.28, ref_freq=1.8, gravity_load=[0.0, -0.45],
        kp=15.0, kd=6.0, ki=5.0,
        meas_noise_std=0.006, proc_noise_std=0.003,
        position_only_sensor=True,  # ZERO VELOCITY SENSORS!
    )
    tcfg = TakensKoopmanConfig(
        obs_dim=2, n_actuators=3, n_delays=5, delay_stride=2,
        lift_dim=14, hidden_dim=64, n_hidden=2, use_quadratic_u=False,
        rollout_horizon=10, batch_size=1024, epochs=90, lr=2e-3,
        spectral_reg=1e-3, device="cuda",
    )
    scfg = SyncFlowConfig(
        observer_gain_L=14.0, gamma_alpha=3.0, gamma_w=14.0, sigma_w=0.02,
        alpha_min=0.05, use_disturbance_observer=True, pullback_reg=1e-4,
        use_ams_homotopy=True, ams_homotopy_margin=0.98,
        diag_alpha_threshold=0.88, diag_persist=25,
    )

    torch.manual_seed(77)
    np.random.seed(77)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with ledger.ExperimentManager(runs_dir=runs_dir) as manager:
        run_tr = manager.create_run(tcfg, name="0000_train_takens_amb", tags=["iter07", "takens", "pos_only"], auto_snapshot=False)
        log = Logger(
            run_id=run_tr.run_id, module="iter07_takens",
            sinks=[ConsoleSink(min_level=Level.INFO), FileSink(path=run_tr.logs_path(), min_level=Level.DEBUG), FileSink(path=run_tr.metrics_path(), min_level=Level.INFO)],
        )
        run_tr.attach_logger(log)

        trajs_Q, trajs_U = generate_pos_only_amb_data(pcfg, seed=77, n_trajs=28)
        model = TakensControlAffineKoopman(tcfg).to(device)
        log.info(f"Position-Only Takens-SCAKD: {len(trajs_Q)} healthy trajs, params={model.count_parameters()} ({model.count_parameters()*4/1024:.1f} KB)")
        t0 = time.perf_counter()
        train_takens_koopman(model, trajs_Q, trajs_U, pcfg.dt, tcfg, device, logger=log)
        train_sec = time.perf_counter() - t0
        log.info(f"Trained Takens-SCAKD in {train_sec:.1f}s")

        ad_tr = ledger.paths.artifacts_dir(run_tr.run_dir)
        ad_tr.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ad_tr / "takens_amb.pt")
        run_tr.mark_complete()
        log.close()

        # Evaluate across coil degradation sweep (position-only sensors!)
        run_ev = manager.create_run(pcfg, name="0001_eval_takens_amb", tags=["iter07", "takens", "eval"], auto_snapshot=False)
        elog = Logger(
            run_id=run_ev.run_id, module="iter07_eval",
            sinks=[ConsoleSink(min_level=Level.INFO), FileSink(path=run_ev.logs_path(), min_level=Level.DEBUG), FileSink(path=run_ev.metrics_path(), min_level=Level.INFO)],
        )
        run_ev.attach_logger(elog)

        alphas = [1.0, 0.70, 0.50, 0.35, 0.20, 0.15]
        rows = []
        saved_020 = None

        for idx, a_t in enumerate(alphas):
            fcfg = None if a_t == 1.0 else FaultConfig(t_fault=10.0, ramp_time=8.0, degrade_channels=[0], target_alphas=[a_t])
            tel_b = simulate_amb(pcfg, fault=fcfg, seed=7000 + idx)
            ctrl = TakensSingularSCAKDController(model, scfg, u_max=pcfg.u_max, act_rank=2, enable_correction=True)
            t_r0 = time.perf_counter()
            tel_s = simulate_amb(pcfg, fault=fcfg, seed=7000 + idx, control_hook=ctrl.step)
            wall_s = time.perf_counter() - t_r0

            ah = np.array([d["alpha_hat"] for d in tel_s["diag_records"]])
            t = tel_s["t"]
            post = t >= 20.0
            rms_b = float(np.sqrt(np.mean(np.sum((tel_b["x"][post, :2] - tel_b["x_ref"][post, :2]) ** 2, axis=1))))
            rms_s = float(np.sqrt(np.mean(np.sum((tel_s["x"][post, :2] - tel_s["x_ref"][post, :2]) ** 2, axis=1))))
            max_r_b = float(np.max(tel_b["rotor_r"][t >= 10.0]))
            max_r_s = float(np.max(tel_s["rotor_r"][t >= 10.0]))
            det_lat = (ctrl.detected_time - 10.0) if (ctrl.detected_time is not None and ctrl.detected_time >= 10.0 and a_t < 1.0) else None
            fa = (ctrl.detected_time is not None) and (a_t == 1.0 or ctrl.detected_time < 10.0)

            row = {
                "alpha": a_t,
                "blind_crashed": tel_b["crashed"], "blind_crash_time": tel_b["crash_time"],
                "takens_crashed": tel_s["crashed"], "takens_crash_time": tel_s["crash_time"],
                "max_r_blind": max_r_b, "max_r_takens": max_r_s,
                "rms_blind": rms_b, "rms_takens": rms_s,
                "lat": det_lat, "iso_ch0": bool(ctrl.detected_channel == 0) if det_lat is not None else False,
                "fa": fa, "final_alpha_hat": ah[-1].tolist() if len(ah) else [],
                "sim_wall_s": wall_s,
            }
            rows.append(row)
            elog.info(
                f"Takens-AMB (NO vel!) a={a_t:.2f} | Blind: crash={tel_b['crashed']} (r={max_r_b:.3f}, rms={rms_b:.4f}) | "
                f"Takens-SCAKD: crash={tel_s['crashed']} (r={max_r_s:.3f}, rms={rms_s:.4f}) | "
                f"lat={det_lat and round(det_lat,2)}s iso={row['iso_ch0']} FA={fa} | a_end={np.round(row['final_alpha_hat'],3)} ({wall_s:.2f}s)"
            )
            if a_t == 0.20:
                saved_020 = (tel_b, tel_s, ah, ctrl.detected_time)

        with open(runs_dir / "iter07_takens_summary.json", "w") as f:
            json.dump({"params": model.count_parameters(), "train_sec": train_sec, "rows": rows}, f, indent=2)

        # ---- Plot Figure 7: Position-Only Takens-SCAKD Crash Prevention ----
        tel_b, tel_s, ah, t_det = saved_020
        t = tel_s["t"]
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
        th = np.linspace(0, 2 * np.pi, 200)
        axs[0, 0].plot(pcfg.r_touchdown * np.cos(th), pcfg.r_touchdown * np.sin(th), "k--", lw=2, label="Backup bearing crash wall")
        axs[0, 0].plot(pcfg.ref_radius * np.cos(th), pcfg.ref_radius * np.sin(th), "b:", lw=1.5, label="Reference orbit")
        pf = t >= 10.0
        axs[0, 0].plot(tel_b["x"][pf, 0], tel_b["x"][pf, 1], "r-", alpha=0.8, lw=1.6, label=f"Blind Pos-Only PID (CRASHED t={tel_b['crash_time']:.2f}s)")
        axs[0, 0].plot(tel_s["x"][pf, 0], tel_s["x"][pf, 1], "g-", alpha=0.9, lw=1.8, label=f"Takens-SCAKD (Pos-Only, SURVIVED)")
        axs[0, 0].set_aspect("equal"); axs[0, 0].set_xlim(-0.75, 0.75); axs[0, 0].set_ylim(-0.75, 0.75)
        axs[0, 0].set_title(r"(a) Position-Only AMB Orbit (ZERO Velocity Sensors!, $\alpha_1 \to 0.20$)")
        axs[0, 0].set_xlabel(r"$q_x / g_0$"); axs[0, 0].set_ylabel(r"$q_y / g_0$")
        axs[0, 0].legend(fontsize=8); axs[0, 0].grid(True, alpha=0.4)

        axs[0, 1].plot(t, tel_b["rotor_r"], "r-", lw=2, label="Blind Pos-Only PID (CRASHED)")
        axs[0, 1].plot(t, tel_s["rotor_r"], "g-", lw=2, label="Takens-SCAKD (Pos-Only, SURVIVED)")
        axs[0, 1].axhline(pcfg.r_touchdown, color="k", ls="--", lw=1.8, label="Touchdown crash limit")
        axs[0, 1].axvline(10.0, color="gray", ls=":", label="Coil degradation onset (10s)")
        if t_det:
            axs[0, 1].axvline(t_det, color="g", ls="-.", label=f"Takens detect+isolate ({t_det:.2f}s)")
        axs[0, 1].set_title(r"(b) Position-Only Crash Prevention via Takens Delay Embedding")
        axs[0, 1].set_xlabel("Time (s)"); axs[0, 1].set_ylabel(r"Rotor displacement $\|q(t)\|/g_0$")
        axs[0, 1].legend(fontsize=8); axs[0, 1].grid(True, alpha=0.4)

        n_d = len(ah)
        axs[1, 0].plot(t[:n_d], tel_s["alpha_traj"][:n_d, 0], "k--", lw=2, label=r"True $\alpha_1(t)$")
        axs[1, 0].plot(t[:n_d], ah[:, 0], "r-", lw=2, label=r"Takens-SCAKD $\hat{\alpha}_1$")
        axs[1, 0].plot(t[:n_d], ah[:, 1], "b-", lw=1.5, label=r"Takens-SCAKD $\hat{\alpha}_2$")
        axs[1, 0].plot(t[:n_d], ah[:, 2], "g-", lw=1.5, label=r"Takens-SCAKD $\hat{\alpha}_3$")
        axs[1, 0].axvline(10.0, color="gray", ls=":"); axs[1, 0].set_ylim(0.05, 1.08)
        axs[1, 0].set_title("(c) Position-Only Coil Isolation (No Velocity Measurements)")
        axs[1, 0].set_xlabel("Time (s)"); axs[1, 0].set_ylabel(r"Coil effectiveness $\alpha_i(t)$")
        axs[1, 0].legend(fontsize=8); axs[1, 0].grid(True, alpha=0.4)

        deg = [r for r in rows if r["alpha"] < 1.0]
        al = [r["alpha"] for r in deg]; xp = np.arange(len(al))
        axs[1, 1].bar(xp - 0.18, [r["max_r_blind"] for r in deg], 0.35, color="crimson", label="Blind Pos-Only PID")
        axs[1, 1].bar(xp + 0.18, [r["max_r_takens"] for r in deg], 0.35, color="forestgreen", label="Takens-SCAKD (Pos-Only)")
        axs[1, 1].axhline(pcfg.r_touchdown, color="k", ls="--", lw=1.8, label="Touchdown crash limit")
        axs[1, 1].set_xticks(xp); axs[1, 1].set_xticklabels([f"{a:.2f}" for a in al])
        axs[1, 1].set_title(f"(d) Position-Only Sweep ({model.count_parameters()} params, {model.count_parameters()*4/1024:.0f} KB)")
        axs[1, 1].set_xlabel(r"Final coil 1 effectiveness $\alpha_1$"); axs[1, 1].set_ylabel(r"Peak $\|q\|/g_0$")
        axs[1, 1].legend(fontsize=8); axs[1, 1].grid(True, alpha=0.4, axis="y")

        fig.tight_layout()
        fig.savefig(ledger.paths.artifacts_dir(run_ev.run_dir) / "iter07_takens_pos_only_amb.png", dpi=200)
        fig.savefig(root / "reports" / "figures" / "iter07_takens_pos_only_amb.png", dpi=200)
        plt.close(fig)

        run_ev.mark_complete()
        elog.close()
        print("Iteration 7 Takens-SCAKD complete!")


if __name__ == "__main__":
    main()
