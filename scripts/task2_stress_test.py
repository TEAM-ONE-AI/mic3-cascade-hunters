"""Task 2 Stress-Test & Uncertainty Calibration Curve Beyond Official Hard Level.

Pushes the locked CascadeInverseSolver (alpha_eff=18.0, theta_floor=0.004, eps_floor=0.15)
past its breaking point across 6 escalating synthetic regimes:
  1. hard_1.0x       : Official hard/mixed level (reference)
  2. hard_1.5x       : 1.5x official hard noise, blur, and axis distortion
  3. hard_2.2x_miss  : 2.2x noise/blur + 25% missing/masked gate columns
  4. hard_3.5x_miss  : 3.5x severe noise (~25% white) + blur + 40% missing columns
  5. ood_strain_ph   : Out-of-distribution PH-breaking strain shift (+-4.5 mV on nu>0 vs nu<0)
  6. offgrid_truth   : Off-grid ground-truth cascades (th=1.05, eps=6, w=0.8 & th=1.06, eps=5, w=0.75)
                       where exact hit is impossible, testing true non-floor sigma calibration!

Saves `results/task2/stress_test.json` and `results/figures/fig8_task2_stress_test_calibration.png`.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cascade_hunters as ch
from cascade_hunters._pseudoexp import TheoryCascade
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
from cascade_hunters.io import mirrored
from mic3.forward_fast import CascadeBank
from mic3.inverse import CascadeInverseSolver, NuisanceConfig, PosteriorCalibration

if Path("./data/hf_cache").exists():
    os.environ.setdefault("CASCADE_HUNTERS_DATA", "./data/hf_cache")
_SOLVER: CascadeInverseSolver | None = None


def _init_worker() -> None:
    global _SOLVER
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    cal = PosteriorCalibration(alpha_eff=18.0, theta_floor=0.004, eps_floor=0.15, w0w1_floor=0.01)
    _SOLVER = CascadeInverseSolver(bank=CascadeBank(), calibration=cal, k_stage2=14, k_stage3=8)


def _solve_stress_item(task: dict[str, Any]) -> dict[str, Any]:
    assert _SOLVER is not None
    cfg = NuisanceConfig.for_pseudo_level("hard")
    if task["regime"] in ("hard_1.5x", "hard_2.2x_miss", "hard_3.5x_miss", "ood_strain_ph"):
        cfg.dv_rel_bound = 0.16
        cfg.v_cnp_bound = 3.2
        cfg.de0_bound = 5.5
        cfg.gamma_bound = 3.2
        cfg.sigma_e_max = 6.0
        cfg.sigma_nu_max = 0.12
    res = _SOLVER.fit(
        task["didv"], task["bias"], task["gate"],
        current=task["current"], level="hard", cfg=cfg,
        col_mask=task.get("col_mask"),
    )
    dt = abs(res.theta - task["true_theta"])
    de = abs(res.eps - task["true_eps"])
    dw = abs(res.w0w1 - task["true_w0w1"])
    exact = int(dt < 1e-6 and de < 1e-6 and dw < 1e-6)
    near = int(dt <= 0.021 and de <= 1.0001 and dw <= 0.051)
    cov2 = int(dt <= 2.0 * res.theta_sigma + 1e-9 and de <= 2.0 * res.eps_sigma + 1e-9)
    cov2_t = int(dt <= 2.0 * res.theta_sigma + 1e-9)
    cov2_e = int(de <= 2.0 * res.eps_sigma + 1e-9)
    nll_ratio = (
        res.candidates[1].final_nll / max(res.candidates[0].final_nll, 1e-6)
        if len(res.candidates) > 1 else 1.0
    )
    return {
        "id": task["id"],
        "regime": task["regime"],
        "true": [task["true_theta"], task["true_eps"], task["true_w0w1"]],
        "pred": [res.theta, res.eps, res.w0w1],
        "dtheta": round(dt, 5),
        "deps": round(de, 4),
        "dw0w1": round(dw, 4),
        "theta_sigma": round(res.theta_sigma, 5),
        "eps_sigma": round(res.eps_sigma, 4),
        "w0w1_sigma": round(res.w0w1_sigma, 4),
        "exact": exact,
        "near": near,
        "cov2": cov2,
        "cov2_theta": cov2_t,
        "cov2_eps": cov2_e,
        "nll_ratio": round(nll_ratio, 3),
        "non_floor_sigma": int(res.theta_sigma > 0.0045 or res.eps_sigma > 0.16),
    }


def _load_offgrid(path: Path) -> tuple[dict, TheoryCascade]:
    r = np.load(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    nu = np.round(r["nu"], 2)
    tc = TheoryCascade(r["w"], nu, r["A_f"].astype(float), r["A_c"].astype(float), {"name": meta["name"]})
    return meta, mirrored(tc)


def build_stress_tasks(n_per_regime: int = 16, seed: int = 88888) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    idx = ch.theory_index()
    cache = {}
    tasks: list[dict[str, Any]] = []

    def _get_tc(name: str):
        if name not in cache:
            cache[name] = ch.load_theory(name, mirror=True)
        return cache[name]

    regimes = [
        ("hard_1.0x", 2.0, 1.0, 0.0, False),
        ("hard_1.5x", 3.0, 1.0, 0.0, False),
        ("hard_2.2x_miss", 2.6, 2.5, 0.25, False),
        ("hard_3.5x_miss", 2.8, 5.5, 0.40, False),
        ("ood_strain_ph", 2.0, 1.5, 0.0, True),
    ]
    k = 0
    for rname, lev_scale, noise_mult, miss_frac, ph_break in regimes:
        for _ in range(n_per_regime):
            row = idx[int(rng.integers(len(idx)))]
            tc = _get_tc(row["name"])
            r = np.random.default_rng(int(rng.integers(2**31)))
            p = params_for(PROFILES["mixed"], lev_scale, r, jitter=(0.8, 1.2))
            p["noise_white"] *= noise_mult
            p["noise_floor"] *= noise_mult
            p["noise_pink"] *= noise_mult
            p["sigma_E"] = min(p["sigma_E"] * (1.0 + 0.25 * (noise_mult - 1.0)), 4.5)
            pe = make_pseudo(tc, p, Grid.like("wong2020-low"), r, max_nu_gap=0.151, noise=True)
            didv = pe["didv"].astype(np.float64)
            bias = pe["bias"].astype(np.float64)
            gate = pe["gate"].astype(np.float64)
            curr = pe["current"].astype(np.float64)

            if ph_break:
                # Out-of-distribution broken PH symmetry: shift nu>0 by +4.5 mV and nu<0 by -4.5 mV
                for j in range(didv.shape[1]):
                    sh = 4.5 if gate[j] >= 0 else -4.5
                    didv[:, j] = np.interp(bias - sh, bias, didv[:, j])
                curr = None  # force free-column mode under OOD shift

            col_mask = np.ones(len(gate), dtype=np.float64)
            if miss_frac > 0:
                drop = r.uniform(size=len(gate)) < miss_frac
                if drop.sum() > len(gate) - 15:
                    drop[:15] = False
                col_mask[drop] = 0.0
                didv[:, drop] = 0.0
                if curr is not None:
                    curr[:, drop] = 0.0

            tasks.append({
                "id": f"st_{k:04d}",
                "regime": rname,
                "bias": bias,
                "gate": gate,
                "didv": didv,
                "current": curr,
                "col_mask": col_mask,
                "true_theta": row["theta"],
                "true_eps": row["eps"],
                "true_w0w1": row["w0w1"],
            })
            k += 1

    # Regime 6: Off-grid ground truth (true params strictly between grid nodes!)
    off_paths = [
        Path("results/offgrid/offgrid_th1.05_w0.8_eps6_T11.6.npz"),
        Path("results/offgrid/offgrid_th1.06_w0.75_eps5_T11.6.npz"),
    ]
    off_loaded = [_load_offgrid(p) for p in off_paths if p.exists()]
    for rep in range(n_per_regime):
        meta, tc = off_loaded[rep % len(off_loaded)]
        r = np.random.default_rng(int(rng.integers(2**31)))
        lev_s = 1.0 if rep % 2 == 0 else 2.0
        p = params_for(PROFILES["mixed"], lev_s, r, jitter=(0.7, 1.3))
        pe = make_pseudo(tc, p, Grid.like("wong2020-low"), r, max_nu_gap=0.151, noise=True)
        tasks.append({
            "id": f"st_{k:04d}",
            "regime": "offgrid_truth",
            "bias": pe["bias"].astype(np.float64),
            "gate": pe["gate"].astype(np.float64),
            "didv": pe["didv"].astype(np.float64),
            "current": pe["current"].astype(np.float64),
            "col_mask": None,
            "true_theta": float(meta["theta"]),
            "true_eps": float(meta["eps"]),
            "true_w0w1": float(meta["w0w1"]),
        })
        k += 1
    return tasks


def make_fig8_stress_test(summary: dict[str, dict[str, Any]]) -> None:
    regimes = list(summary.keys())
    labels = [
        "1.0× Hard\n(official)",
        "1.5× Hard\n(extreme warp)",
        "2.2× Hard\n+25% missing",
        "3.5× Hard\n+40% missing",
        "OOD Strain\n(±4.5 mV PH)",
        "Off-Grid Truth\n(1.05°, w=0.75)",
    ]
    x = np.arange(len(regimes))
    exact = [summary[r]["exact_rate"] for r in regimes]
    near = [summary[r]["near_rate"] for r in regimes]
    cov2 = [summary[r]["cov2_rate"] for r in regimes]
    ts = [summary[r]["mean_theta_sigma"] for r in regimes]
    dt = [summary[r]["mean_dtheta"] for r in regimes]
    non_fl = [summary[r]["non_floor_frac"] for r in regimes]

    fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.6))
    wb = 0.25
    axs[0].bar(x - wb, exact, width=wb, color="#1f77b4", label="Exact-hit rate")
    axs[0].bar(x, near, width=wb, color="#2ca02c", label="Near-hit rate")
    axs[0].bar(x + wb, cov2, width=wb, color="#ff7f0e", label="Empirical 2σ coverage")
    axs[0].axhline(0.95, color="black", ls=":", lw=1.0, label="Nominal 95% (2σ)")
    for i in range(len(regimes)):
        axs[0].text(x[i] + wb, cov2[i] + 0.02, f"{cov2[i]:.2f}", ha="center", va="bottom", fontsize=7.5)
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(labels, fontsize=7.8)
    axs[0].set_ylim(0.0, 1.15)
    axs[0].set_ylabel("Rate / Coverage")
    axs[0].set_title("Stress-Test Degradation Curve: Accuracy & 2σ Coverage", fontweight="bold")
    axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    axs[0].grid(axis="y", alpha=0.25)

    axs[1].plot(x, dt, "o-", color="#d62728", lw=2.0, ms=6, label="Mean |Δθ| error (deg)")
    axs[1].plot(x, ts, "s--", color="#1f77b4", lw=2.0, ms=6, label="Mean predicted θ_σ (deg)")
    axs[1].plot(x, [2.0 * v for v in ts], "^:", color="#ff7f0e", lw=1.6, ms=5.5, label="Mean 2θ_σ interval (deg)")
    ax2 = axs[1].twinx()
    ax2.bar(x, non_fl, width=0.35, color="#9467bd", alpha=0.22, label="Frac. non-floor σ")
    ax2.set_ylabel("Fraction with non-floor posterior σ", color="#6a3d9a")
    ax2.set_ylim(0.0, 1.2)
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(labels, fontsize=7.8)
    axs[1].set_ylabel("Twist angle scale (deg)")
    axs[1].set_title("Uncertainty Responsiveness Under Severe & Off-Grid Regimes", fontweight="bold")
    axs[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    axs[1].grid(alpha=0.25)

    fig.suptitle("Task 2 — Solver Stress-Testing Beyond Official Hard Level & True Uncertainty Calibration",
                 fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(Path("results/figures/fig8_task2_stress_test_calibration.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    tasks = build_stress_tasks(n_per_regime=16, seed=88888)
    print(f"=== Running Task 2 Stress-Test ({len(tasks)} items across 6 regimes, workers=10) ===", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=10, initializer=_init_worker) as ex:
        futs = {ex.submit(_solve_stress_item, t): t["id"] for t in tasks}
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 16 == 0 or done == len(tasks):
                print(f"  completed {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    regimes = ["hard_1.0x", "hard_1.5x", "hard_2.2x_miss", "hard_3.5x_miss", "ood_strain_ph", "offgrid_truth"]
    summary = {}
    print("\n=== Stress-Test & Uncertainty Calibration Summary ===")
    print(f"{'regime':16s} {'n':>3s} {'exact':>6s} {'near':>6s} {'cov2s':>6s} {'|dth|':>7s} {'th_sig':>7s} {'|deps|':>6s} {'ep_sig':>6s} {'non_fl':>6s} {'med_rat':>7s}")
    for reg in regimes:
        sub = [r for r in results if r["regime"] == reg]
        s = {
            "n": len(sub),
            "exact_rate": round(float(np.mean([r["exact"] for r in sub])), 4),
            "near_rate": round(float(np.mean([r["near"] for r in sub])), 4),
            "cov2_rate": round(float(np.mean([r["cov2"] for r in sub])), 4),
            "cov2_theta_rate": round(float(np.mean([r["cov2_theta"] for r in sub])), 4),
            "cov2_eps_rate": round(float(np.mean([r["cov2_eps"] for r in sub])), 4),
            "mean_dtheta": round(float(np.mean([r["dtheta"] for r in sub])), 5),
            "mean_theta_sigma": round(float(np.mean([r["theta_sigma"] for r in sub])), 5),
            "mean_deps": round(float(np.mean([r["deps"] for r in sub])), 4),
            "mean_eps_sigma": round(float(np.mean([r["eps_sigma"] for r in sub])), 4),
            "non_floor_frac": round(float(np.mean([r["non_floor_sigma"] for r in sub])), 4),
            "median_nll_ratio": round(float(np.median([r["nll_ratio"] for r in sub])), 2),
        }
        summary[reg] = s
        print(f"{reg:16s} {s['n']:3d} {s['exact_rate']:6.2f} {s['near_rate']:6.2f} {s['cov2_rate']:6.2f} "
              f"{s['mean_dtheta']:7.4f} {s['mean_theta_sigma']:7.4f} {s['mean_deps']:6.2f} {s['mean_eps_sigma']:6.2f} "
              f"{s['non_floor_frac']:6.2f} {s['median_nll_ratio']:7.2f}")

    out_dir = Path("results/task2")
    (out_dir / "stress_test.json").write_text(json.dumps({"summary": summary, "items": results}, indent=2) + "\n")
    make_fig8_stress_test(summary)
    print("Saved results/task2/stress_test.json & results/figures/fig8_task2_stress_test_calibration.png")


if __name__ == "__main__":
    main()
