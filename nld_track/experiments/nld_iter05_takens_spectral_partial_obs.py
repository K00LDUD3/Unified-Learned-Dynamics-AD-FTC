"""Track 2 — Iteration 5: Parallel-Space Classification Unification — Takens-Spectral Partial
Observability on Position-Only 4D Unstable AMB (ZERO Velocity Sensors Anywhere in the Loop!).

Demonstrates Class B of our Parallel-Space Classification:
  - Class A: Full-state Koopman Eigenfunction Lifting  (x -> [x_n; phi(x_n)] in P)
  - Class B: Partial-state Takens Delay-Coordinate Spectral Lifting (q_delay -> [s_n; phi(s_n)] in P)
Both map into the EXACT SAME Real-Jordan Spectral Parallel Space P and run the exact same
continuous-time decoupled spectral observer + Zero-Bias Proximal Fisher + Exact-RPI engine!

Tests position-only 4D AMB (velocity probe literally zeroed out!) across healthy, step-load
confounder, severity sweep alpha_1 in [0.70, 0.50, 0.35], and 5-seed crash prevention!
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

from scakd.amb_plant import AMBPlantConfig, simulate_amb
from scakd.config import FaultConfig
from scakd.baselines import compute_audit_metrics

from ps_nld.config import SpectralSyncConfig, init_track2_root
from ps_nld.takens_spectral import (
    TakensSpectralConfig,
    TakensSpectralController,
    TakensSpectralParallelSpace,
    train_takens_spectral,
)


def generate_pos_only_amb_data(cfg: AMBPlantConfig, n_trajs: int = 24, seed: int = 2500):
    rng = np.random.default_rng(seed)
    Qs, Us = [], []
    for i in range(n_trajs):
        x0 = np.concatenate([rng.uniform(-0.24, 0.24, size=2), rng.uniform(-0.40, 0.40, size=2)])
        fr = rng.uniform(0.5, 4.5, size=(3, 3))
        ph = rng.uniform(0.0, 2.0 * np.pi, size=(3, 3))
        am = rng.uniform(0.10, 0.20, size=(3, 3))
        def u_exc(t_now, _y, ub, fr=fr, ph=ph, am=am):
            return ub + np.sum(am * np.sin(fr * t_now + ph), axis=1)
        p_i = cfg.replace(ref_radius=float(rng.uniform(0.14, 0.30)))
        tel = simulate_amb(p_i, fault=None, seed=seed + i, x0_override=x0, t_end_override=14.0,
                           u_override_fn=u_exc if i >= 4 else None)
        if not tel["crashed"]:
            Qs.append(tel["y"][:, :2])  # ONLY 2D position! Zero velocity ever seen!
            Us.append(tel["u_cmd"])
    return Qs, Us


def main() -> None:
    t2_root = init_track2_root()
    runs_dir = anchor.paths.from_root("runs", "nld_iter05_takens_spectral_partial_obs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = t2_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pcfg_po = AMBPlantConfig(
        dt=0.005, t_end=32.0, kappa=1.4, c_damp=0.20, u_max=0.90, r_touchdown=0.65,
        ref_radius=0.28, ref_freq=1.8, gravity_load=[0.0, -0.45], kp=15.0, kd=6.0, ki=5.0,
        meas_noise_std=0.004, proc_noise_std=0.002, position_only_sensor=True,
    )
    tcfg = TakensSpectralConfig(
        obs_dim=2, n_actuators=3, n_delays=5, delay_stride=2,
        n_complex_pairs=4, n_real_modes=4, hidden_dim=64, n_hidden=2,
        pde_weight=0.03, ortho_weight=0.03, rollout_horizon=8,
        batch_size=512, epochs=110, lr=3.0e-3, device=str(device),
    )

    with ledger.ExperimentManager(runs_dir=runs_dir) as manager:
        run = manager.create_run(tcfg, name="takens_spectral_pos_only_amb", tags=["track2", "nld_iter05", "takens", "partial_obs"], auto_snapshot=False)
        log = Logger(
            run_id=run.run_id, module="nld_iter05",
            sinks=[ConsoleSink(min_level=Level.INFO), FileSink(path=run.logs_path(), min_level=Level.DEBUG)],
        )
        run.attach_logger(log)

        existing = sorted((t2_root / "runs" / "nld_iter05_takens_spectral_partial_obs").rglob("takens_spectral_amb.pt"), key=lambda p: p.stat().st_mtime)
        model = TakensSpectralParallelSpace(tcfg)
        if existing:
            log.info(f"Reusing trained Position-Only TakensSpectralParallelSpace checkpoint: {existing[-1].name}")
            model.load_state_dict(torch.load(existing[-1], map_location="cpu", weights_only=True))
            model.eval()
        else:
            log.info(f"Training Position-Only TakensSpectralParallelSpace on {device} (ZERO velocity sensors!)...")
            Qs, Us = generate_pos_only_amb_data(pcfg_po, n_trajs=24, seed=2500)
            model = model.to(device)
            t0 = time.perf_counter()
            train_takens_spectral(model, Qs, Us, dt=pcfg_po.dt, cfg=tcfg, device=device, logger=log, stride=6)
            model = model.cpu().eval()
            torch.save(model.state_dict(), ledger.paths.artifacts_dir(run.run_dir) / "takens_spectral_amb.pt")
        w = model.extract_numpy_weights()
        log.info(f"Takens-Spectral ready | params={model.count_parameters()} ({model.count_parameters()*4/1024:.1f} KB) | "
                 f"learned omegas={np.round(w['omegas'], 2).tolist()} | real_lambdas={np.round(w['real_lambdas'], 2).tolist()}")

        # Scale proximal damping lam_a & cauchy_delta cleanly to B_act in 10D Takens delay space!
        b_scale2 = float(np.mean(np.sum(w["B0"] ** 2, axis=0)))
        scfg_t = SpectralSyncConfig(
            observer_gain_L=16.0, omega_d=14.0, omega_dc=2.5, beta_f=0.75,
            lam_a=max(0.02, 0.08 * b_scale2), tau_a=0.18,
            cauchy_delta=max(0.10, 0.65 * np.sqrt(b_scale2)), prior_anchor=max(0.002, 0.006 * b_scale2),
            diag_alpha_threshold=0.83, diag_persist=35,
            warmup_s=2.5, transp_thr=0.93, use_lyapunov_clf=False,
        )
        log.info(f"Takens scale-matched proximal params: b_scale2={b_scale2:.4f}, lam_a={scfg_t.lam_a:.4f}, cauchy={scfg_t.cauchy_delta:.4f}")

        # 3-scalar strictly healthy-only baseline calibration (eliminates static gravity-bias offset in constant B0!)
        cal_ctrl = TakensSpectralController(model, scfg_t.replace(transp_thr=0.01), u_max=pcfg_po.u_max)
        tel_cal = simulate_amb(pcfg_po, fault=None, seed=25999, control_hook=lambda t, dt, y, xr, vb, ub: (ub, cal_ctrl.step(t, dt, y, xr, vb, ub)[1]))
        a_cal = np.clip(np.mean([d["alpha_hat"] for d in tel_cal["diag_records"][1500:]], axis=0), 0.50, 1.15)
        log.info(f"Healthy-orbit 3-scalar baseline calibration a_cal = {np.round(a_cal, 3).tolist()}")

        # Evaluate across severities (5 seeds each!)
        results = {}
        traces_35 = {}
        for cname, fc, dist, ps_t in [
            ("healthy",         None, 0.0, 12.0),
            ("step_dist",       None, 0.30, 14.0),
            ("ramp_0.50",       FaultConfig(t_fault=10.0, ramp_time=8.0, degrade_channels=[0], target_alphas=[0.50]), 0.0, 20.0),
            ("ramp_0.35_crash", FaultConfig(t_fault=10.0, ramp_time=8.0, degrade_channels=[0], target_alphas=[0.35]), 0.0, 20.0),
            ("ramp_0.25_ext",   FaultConfig(t_fault=10.0, ramp_time=8.0, degrade_channels=[0], target_alphas=[0.25]), 0.0, 20.0),
        ]:
            pr = pcfg_po.replace(dist_amp=dist, dist_onset=12.0)
            rb, rt, cb, ct, fas, isos, lats = [], [], [], [], [], [], []
            for s in range(5):
                tb = simulate_amb(pr, fault=fc, seed=25100 + s)
                ctrl = TakensSpectralController(model, scfg_t, u_max=pr.u_max, alpha_healthy_cal=a_cal)
                tt = simulate_amb(pr, fault=fc, seed=25100 + s, control_hook=ctrl.step)
                mb = compute_audit_metrics(tb, "amb", fc.t_fault if fc else None, ps_t, pr.u_max)
                mt = compute_audit_metrics(tt, "amb", fc.t_fault if fc else None, ps_t, pr.u_max, ctrl)
                rb.append(mb["rms_post"]); rt.append(mt["rms_post"])
                cb.append(int(mb["crashed"])); ct.append(int(mt["crashed"]))
                fas.append(int(mt["false_alarm"]))
                if mt["isolated"] is not None: isos.append(int(mt["isolated"]))
                if mt["det_latency_s"] is not None: lats.append(mt["det_latency_s"])
                if cname == "ramp_0.35_crash" and s == 0:
                    traces_35 = {"blind": tb, "takens": tt}
            results[cname] = {
                "blind_crash": float(np.mean(cb)), "takens_crash": float(np.mean(ct)),
                "blind_rms": float(np.mean(rb)), "takens_rms": float(np.mean(rt)),
                "fa_rate": float(np.mean(fas)),
                "iso_rate": float(np.mean(isos)) if isos else None,
                "lat_mean": float(np.mean(lats)) if lats else None,
            }
            log.info(f"Takens-Spectral Pos-Only [{cname:15s}]: Crash {np.mean(cb)*100:3.0f}%->{np.mean(ct)*100:3.0f}% | "
                     f"RMS {np.mean(rb):.4f}->{np.mean(rt):.4f} | FA={np.mean(fas)*100:3.0f}% | "
                     f"Iso={None if not isos else f'{np.mean(isos)*100:.0f}%'} | Lat={None if not lats else f'{np.mean(lats):.2f}s'}")

        # CPU latency benchmark
        ctrl_bm = TakensSpectralController(model, scfg_t, u_max=0.90)
        y_s, xr_s, vb_s, ub_s = np.array([0.2, 0.1, 0.0, 0.0]), np.zeros(4), np.array([0.5, 0.2]), np.array([0.2, -0.1, -0.1])
        for k in range(100): ctrl_bm.step(k * 0.005, 0.005, y_s, xr_s, vb_s, ub_s)
        t0 = time.perf_counter()
        for k in range(3000): ctrl_bm.step((100 + k) * 0.005, 0.005, y_s, xr_s, vb_s, ub_s)
        us_step = (time.perf_counter() - t0) / 3000 * 1e6
        log.info(f"Takens-Spectral CPU Latency: {us_step:.1f} us/step ({model.count_parameters()*4/1024:.1f} KB, {5000/us_step:.1f}x real-time headroom!)")

        with open(runs_dir / "nld_iter05_summary.json", "w") as f:
            json.dump({"params": model.count_parameters(), "kb": model.count_parameters() * 4 / 1024, "us_per_step": us_step, "results": results}, f, indent=2)

        # Plot Figure 5
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
        # (a) Rotor radius crash prevention at alpha_1 = 0.35 (Position-Only!)
        tb35 = traces_35["blind"]; tt35 = traces_35["takens"]
        axs[0].plot(tb35["t"], tb35["rotor_r"], "r--", lw=1.8, label="Blind Pos-Only PID (CRASHES!)")
        axs[0].plot(tt35["t"], tt35["rotor_r"], "g-", lw=2.2, label="Takens-Spectral PS-NLD (Safe!)")
        axs[0].axhline(0.65, color="black", ls=":", lw=1.5, label=r"Backup wall $r_{\mathrm{crash}}=0.65$")
        axs[0].axvline(10.0, color="gray", ls="--", lw=1.0)
        axs[0].set_xlabel("Time $t$ (s)"); axs[0].set_ylabel(r"Rotor displacement $\|q(t)\|$")
        axs[0].set_title(r"(a) Position-Only AMB Crash Prevention ($\alpha_1 \to 0.35$)")
        axs[0].legend(fontsize=8); axs[0].grid(True, alpha=0.35)

        # (b) Alpha_hat isolation using ZERO velocity sensors
        ah = np.array([d["alpha_hat"] for d in tt35["diag_records"]])
        t_t = tt35["t"][: len(ah)]
        for ch, c in enumerate(["crimson", "darkorange", "steelblue"]):
            axs[1].plot(t_t, ah[:, ch], color=c, lw=2.0, label=rf"Coil {ch+1} $\hat{{\alpha}}_{ch+1}(t)$")
        axs[1].plot(t_t, tt35["alpha_traj"][: len(ah), 0], "k--", lw=1.4, label=r"True Coil 1 $\alpha_1(t)$")
        axs[1].set_xlabel("Time $t$ (s)"); axs[1].set_ylabel(r"Inferred $\hat{\alpha}_i(t)$")
        axs[1].set_ylim(0.20, 1.06); axs[1].set_title("(b) Coil Isolation from 2D Position Delays Only")
        axs[1].legend(fontsize=8, loc="lower left"); axs[1].grid(True, alpha=0.35)

        # (c) Severity bar comparison (5-seed mean RMS & Crash %)
        cs = ["ramp_0.50", "ramp_0.35_crash", "ramp_0.25_ext"]
        xl = [r"$\alpha_1=0.50$", r"$\alpha_1=0.35$", r"$\alpha_1=0.25$"]
        xp = np.arange(len(cs))
        axs[2].bar(xp - 0.18, [results[c]["blind_rms"] for c in cs], 0.35, color="crimson", alpha=0.85, label="Blind Pos-Only PID")
        axs[2].bar(xp + 0.18, [results[c]["takens_rms"] for c in cs], 0.35, color="forestgreen", alpha=0.90, label="Takens-Spectral PS-NLD")
        for i, c in enumerate(cs):
            axs[2].text(xp[i] - 0.18, results[c]["blind_rms"] + 0.02, f"{results[c]['blind_crash']*100:.0f}% cr", ha="center", fontsize=7.5, color="crimson", fontweight="bold")
            axs[2].text(xp[i] + 0.18, results[c]["takens_rms"] + 0.02, f"{results[c]['takens_crash']*100:.0f}% cr", ha="center", fontsize=7.5, color="darkgreen", fontweight="bold")
        axs[2].set_xticks(xp); axs[2].set_xticklabels(xl)
        axs[2].set_ylabel("Post-ramp RMS rotor error"); axs[2].set_ylim(0, max(results[c]["blind_rms"] for c in cs) * 1.25)
        axs[2].set_title("(c) Position-Only 5-Seed Summary (Zero Velocity Probes)")
        axs[2].legend(fontsize=8); axs[2].grid(True, alpha=0.35, axis="y")

        fig.suptitle("Track 2 (Iter 5): Class B Parallel Space — Takens-Spectral Position-Only 4D AMB", fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(ledger.paths.artifacts_dir(run.run_dir) / "nld_iter05_takens_spectral.png", dpi=200)
        fig.savefig(fig_dir / "nld_iter05_takens_spectral.png", dpi=200)
        plt.close(fig)

        run.mark_complete()
        log.close()
        print("Track 2 Iteration 5 complete!")


if __name__ == "__main__":
    main()
