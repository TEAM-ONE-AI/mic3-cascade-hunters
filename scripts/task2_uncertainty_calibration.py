"""Weakness 2 & Priority 3: Comprehensive Multi-Level Off-Grid & Leave-Node-Out Uncertainty Calibration.

Evaluates the locked CascadeInverseSolver (alpha_eff=18.0, theta_floor=0.004, eps_floor=0.15, w0w1_floor=0.01)
across a large, diverse unseen off-grid benchmark:
- Uses ALL 19 unseen blind T=11.6K off-grid cascades (18-point mini-grid: theta in {1.04, 1.06, 1.08},
  eps in {4.5, 5.0, 5.5}, w0/w1 in {0.70, 0.75} + th1.05_w0.8_eps6_T11.6)
- 8 independent random distortions per cascade spanning easy, medium, hard, and 1.5x hard = 152 unseen maps!
- PLUS a leave-parameter-out test (holding out 6 unseen on-grid cascades from the solver bank, 8 distortions each = 48 maps)
- Computes empirical coverage at 50%, 68%, 90%, and 95% nominal credibility levels
  (z = 0.6745, 1.000, 1.6449, 1.960), average interval widths, per-parameter calibration
  (theta, eps, w0/w1 separately), and simultaneous 3-parameter coverage!
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

import cascade_hunters as ch
from cascade_hunters._pseudoexp import TheoryCascade
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
from cascade_hunters.io import mirrored
from mic3.forward_fast import CascadeBank
from mic3.inverse import CascadeInverseSolver, PosteriorCalibration

if Path("./data/hf_cache").exists():
    os.environ.setdefault("CASCADE_HUNTERS_DATA", "./data/hf_cache")

_SOLVER: CascadeInverseSolver | None = None
_BANK: CascadeBank | None = None
Z_LEVELS = {"50%": 0.67449, "68%": 1.00000, "90%": 1.64485, "95%": 1.95996}


def _init_worker() -> None:
    global _SOLVER, _BANK
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    _BANK = CascadeBank()
    cal = PosteriorCalibration(alpha_eff=18.0, theta_floor=0.004, eps_floor=0.15, w0w1_floor=0.01)
    _SOLVER = CascadeInverseSolver(bank=_BANK, calibration=cal, k_stage2=14, k_stage3=8)


def _solve_one(task: dict[str, Any]) -> dict[str, Any]:
    assert _SOLVER is not None and _BANK is not None
    # For leave-node-out tasks, temporarily exclude the true cascade from the bank
    exclude = task.get("exclude_cascade")
    if exclude:
        orig_entries = _BANK.entries
        _BANK.entries = [e for e in orig_entries if e.name != exclude]
        try:
            res = _SOLVER.fit(task["didv"], task["bias"], task["gate"], current=task["current"], level=task["level"])
        finally:
            _BANK.entries = orig_entries
    else:
        res = _SOLVER.fit(task["didv"], task["bias"], task["gate"], current=task["current"], level=task["level"])

    dt = abs(res.theta - task["true_theta"])
    de = abs(res.eps - task["true_eps"])
    dw = abs(res.w0w1 - task["true_w0w1"])
    return {
        "id": task["id"],
        "suite": task["suite"],
        "level": task["level"],
        "true_name": task["true_name"],
        "true": [task["true_theta"], task["true_eps"], task["true_w0w1"]],
        "pred": [res.theta, res.eps, res.w0w1],
        "dtheta": round(dt, 5),
        "deps": round(de, 4),
        "dw0w1": round(dw, 4),
        "theta_sigma": round(res.theta_sigma, 5),
        "eps_sigma": round(res.eps_sigma, 4),
        "w0w1_sigma": round(res.w0w1_sigma, 4),
        "near_2d": int(dt <= 0.021 and de <= 1.0001 and dw <= 0.051),
        "non_floor": int(res.theta_sigma > 0.0045 or res.eps_sigma > 0.16 or res.w0w1_sigma > 0.012),
    }


def _summarize_calibration(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    dt = np.array([r["dtheta"] for r in items])
    de = np.array([r["deps"] for r in items])
    dw = np.array([r["dw0w1"] for r in items])
    ts = np.array([r["theta_sigma"] for r in items])
    es = np.array([r["eps_sigma"] for r in items])
    ws = np.array([r["w0w1_sigma"] for r in items])

    levels_out = {}
    for lbl, z in Z_LEVELS.items():
        ct = float(np.mean(dt <= z * ts + 1e-9))
        ce = float(np.mean(de <= z * es + 1e-9))
        cw = float(np.mean(dw <= z * ws + 1e-9))
        c2 = float(np.mean((dt <= z * ts + 1e-9) & (de <= z * es + 1e-9)))
        c3 = float(np.mean((dt <= z * ts + 1e-9) & (de <= z * es + 1e-9) & (dw <= z * ws + 1e-9)))
        levels_out[lbl] = {
            "z": round(z, 4),
            "theta_cov": round(ct, 4),
            "eps_cov": round(ce, 4),
            "w0w1_cov": round(cw, 4),
            "joint_theta_eps_cov": round(c2, 4),
            "simultaneous_3param_cov": round(c3, 4),
            "mean_theta_width": round(float(2.0 * z * np.mean(ts)), 5),
            "mean_eps_width": round(float(2.0 * z * np.mean(es)), 4),
            "mean_w0w1_width": round(float(2.0 * z * np.mean(ws)), 4),
        }

    return {
        "n": n,
        "near_rate": round(float(np.mean([r["near_2d"] for r in items])), 4),
        "non_floor_frac": round(float(np.mean([r["non_floor"] for r in items])), 4),
        "mean_dtheta": round(float(np.mean(dt)), 5),
        "mean_deps": round(float(np.mean(de)), 4),
        "mean_dw0w1": round(float(np.mean(dw)), 4),
        "mean_theta_sigma": round(float(np.mean(ts)), 5),
        "mean_eps_sigma": round(float(np.mean(es)), 4),
        "mean_w0w1_sigma": round(float(np.mean(ws)), 4),
        "coverage_by_nominal": levels_out,
    }


def main() -> None:
    rng = np.random.default_rng(20261216)
    tasks: list[dict[str, Any]] = []
    k = 0

    # Suite 1: All blind T=11.6K off-grid cascades (19 distinct unseen physical parameter points x 8 = 152 maps!)
    off_files = sorted(Path("results/offgrid").glob("offgrid_*_T11.6.npz"))
    dist_specs = [
        ("easy", 0.5, "mixed"), ("easy", 0.5, "miscalibrated"),
        ("medium", 1.0, "mixed"), ("medium", 1.0, "miscalibrated"),
        ("medium", 1.0, "warm-broad"), ("hard", 2.0, "mixed"),
        ("hard", 2.0, "miscalibrated"), ("hard", 2.5, "mixed"),
    ]
    for p in off_files:
        meta = json.loads(p.with_suffix(".json").read_text())
        r_npz = np.load(p)
        tc = mirrored(TheoryCascade(
            r_npz["w"], np.round(r_npz["nu"], 2),
            r_npz["A_f"].astype(float), r_npz["A_c"].astype(float),
            {"name": meta["name"]},
        ))
        for lev_lbl, scale, prof in dist_specs:
            r = np.random.default_rng(int(rng.integers(2**31)))
            par = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
            pe = make_pseudo(tc, par, Grid.like("wong2020-low"), r, max_nu_gap=0.151, noise=True)
            tasks.append({
                "id": f"cal_{k:04d}",
                "suite": "unseen_offgrid",
                "level": lev_lbl,
                "true_name": meta["name"],
                "true_theta": float(meta["theta"]),
                "true_eps": float(meta["eps"]),
                "true_w0w1": float(meta["w0w1"]),
                "bias": pe["bias"].astype(np.float64),
                "gate": pe["gate"].astype(np.float64),
                "didv": pe["didv"].astype(np.float64),
                "current": pe["current"].astype(np.float64),
                "exclude_cascade": None,
            })
            k += 1

    # Suite 2: Leave-node-out on-grid test (6 interior grid points withheld from solver bank x 8 = 48 maps!)
    holdout_nodes = [
        "th1.04_xi10_eps6", "th1.06_xi10_eps6", "th1.06_xi10_eps8",
        "th1.04_w0.7_xi10_eps6", "th1.06_w0.9_xi10_eps6", "th1.08_xi10_eps5",
    ]
    idx_by = {r["name"]: r for r in ch.theory_index()}
    for cname in holdout_nodes:
        row = idx_by[cname]
        tc = ch.load_theory(cname, mirror=True)
        for lev_lbl, scale, prof in dist_specs:
            r = np.random.default_rng(int(rng.integers(2**31)))
            par = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
            pe = make_pseudo(tc, par, Grid.like("wong2020-low"), r, max_nu_gap=0.151, noise=True)
            tasks.append({
                "id": f"cal_{k:04d}",
                "suite": "leave_node_out",
                "level": lev_lbl,
                "true_name": cname,
                "true_theta": float(row["theta"]),
                "true_eps": float(row["eps"]),
                "true_w0w1": float(row["w0w1"]),
                "bias": pe["bias"].astype(np.float64),
                "gate": pe["gate"].astype(np.float64),
                "didv": pe["didv"].astype(np.float64),
                "current": pe["current"].astype(np.float64),
                "exclude_cascade": cname,
            })
            k += 1

    print(f"=== Running Multi-Level Uncertainty Calibration ({len(tasks)} unseen maps, workers=12) ===", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        futs = {ex.submit(_solve_one, t): t["id"] for t in tasks}
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  completed {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    suites = {
        "unseen_offgrid": _summarize_calibration([r for r in results if r["suite"] == "unseen_offgrid"]),
        "leave_node_out": _summarize_calibration([r for r in results if r["suite"] == "leave_node_out"]),
        "combined_unseen": _summarize_calibration(results),
    }
    print("\n=== Multi-Level Calibration Summary ===")
    for sname, s in suites.items():
        print(f"\n[{sname}] n={s['n']}, near={s['near_rate']:.3f}, non_floor={s['non_floor_frac']:.1%}, "
              f"|dth|={s['mean_dtheta']:.4f} (sig={s['mean_theta_sigma']:.4f}), "
              f"|deps|={s['mean_deps']:.3f} (sig={s['mean_eps_sigma']:.3f}), "
              f"|dw|={s['mean_dw0w1']:.4f} (sig={s['mean_w0w1_sigma']:.4f})")
        for lvl, m in s["coverage_by_nominal"].items():
            print(f"    nominal {lvl:3s} (z={m['z']:.2f}): θ={m['theta_cov']:.2f} (w={m['mean_theta_width']:.4f}°), "
                  f"ε={m['eps_cov']:.2f} (w={m['mean_eps_width']:.3f}), w0/w1={m['w0w1_cov']:.2f}, "
                  f"joint(θ,ε)={m['joint_theta_eps_cov']:.2f}, all3={m['simultaneous_3param_cov']:.2f}")

    out_path = Path("results/task2/uncertainty_calibration_multilevel.json")
    out_path.write_text(json.dumps({"suites": suites, "n_offgrid_points": len(off_files), "items": results}, indent=2) + "\n")
    print(f"\nSaved {out_path} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
