"""Task 2: Synthetic benchmark, posterior calibration, held-out dev eval, and test submission.

Zero leakage protocol:
- All development, ablation, and posterior uncertainty calibration uses ONLY synthetic
  pseudo-experiments generated from `theory/ipt` + `cascade_hunters.forward` with fresh seeds.
- `pseudo/dev` (60 items) is strictly held out for final unbiased validation.
- `pseudo/test` (240 items) predictions are written to `submissions/submission.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
from cascade_hunters.score import report, score
from mic3.forward_fast import CascadeBank
from mic3.inverse import CascadeInverseSolver, PosteriorCalibration
from mic3.mlflow_utils import log_mlflow_run

# Worker-local globals to avoid serializing CascadeBank across processes
_WORKER_SOLVER: CascadeInverseSolver | None = None


def _init_worker(k_stage2: int, k_stage3: int) -> None:
    global _WORKER_SOLVER
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    bank = CascadeBank()
    _WORKER_SOLVER = CascadeInverseSolver(bank=bank, k_stage2=k_stage2, k_stage3=k_stage3)


def _solve_one_item(task: dict) -> dict:
    assert _WORKER_SOLVER is not None
    t0 = time.time()
    res = _WORKER_SOLVER.fit(
        task["didv"],
        task["bias"],
        task["gate"],
        current=task.get("current"),
        v_set=task.get("v_set", -75.0),
        i_set=task.get("i_set", -0.55),
        level=task.get("level"),
    )
    elapsed = time.time() - t0
    top_cands = [
        {
            "name": c.name,
            "theta": c.theta,
            "eps": c.eps,
            "w0w1": c.w0w1,
            "coarse_corr": c.coarse_corr,
            "stage2_nll": c.stage2_nll,
            "final_nll": c.final_nll,
        }
        for c in res.candidates
    ]
    return {
        "id": task["id"],
        "level": task.get("level"),
        "profile": task.get("profile"),
        "theta": res.theta,
        "eps": res.eps,
        "w0w1": res.w0w1,
        "theta_sigma": res.theta_sigma,
        "eps_sigma": res.eps_sigma,
        "w0w1_sigma": res.w0w1_sigma,
        "map_cascade": res.map_cascade,
        "best_params": res.best_params,
        "candidates": top_cands,
        "elapsed_s": elapsed,
    }


def generate_synthetic_set(n_per_level: int = 80, seed: int = 77777) -> tuple[list[dict], dict[str, dict]]:
    """Generate an independent synthetic pseudo-experiment benchmark matching _pseudo_set.py."""
    rng = np.random.default_rng(seed)
    idx = ch.theory_index()
    cache = {}
    tasks: list[dict] = []
    answers: dict[str, dict] = {}
    k = 0
    for lev, scale in LEVELS.items():
        profs = [list(PROFILES)[i % len(PROFILES)] for i in range(n_per_level)]
        rng.shuffle(profs)
        for prof in profs:
            row = idx[int(rng.integers(len(idx)))]
            name = row["name"]
            if name not in cache:
                cache[name] = ch.load_theory(name, mirror=True)
            item_seed = int(rng.integers(2**31))
            r = np.random.default_rng(item_seed)
            p = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
            pe = make_pseudo(cache[name], p, Grid.like("wong2020-low"), r, max_nu_gap=0.151, noise=True)
            pid = f"syn_{k:04d}"
            k += 1
            tasks.append({
                "id": pid,
                "level": lev,
                "profile": prof,
                "bias": pe["bias"].astype(np.float32),
                "gate": pe["gate"].astype(np.float32),
                "didv": pe["didv"].astype(np.float32),
                "current": pe["current"].astype(np.float32),
                "v_set": p["V_set"],
                "i_set": p["I_set"],
            })
            answers[pid] = {
                "id": pid,
                "level": lev,
                "profile": prof,
                "cascade": name,
                "theta": row["theta"],
                "eps": row["eps"],
                "w0w1": row["w0w1"],
                "params": p,
            }
    return tasks, answers


def rescore_with_calibration(
    raw_results: list[dict],
    cal: PosteriorCalibration,
) -> dict[str, dict]:
    """Recompute posterior predictions & sigmas from stored candidate NLLs."""
    sub: dict[str, dict] = {}
    for rec in raw_results:
        cands = rec["candidates"]
        nlls = np.array([c["final_nll"] for c in cands], dtype=np.float64)
        thetas = np.array([c["theta"] for c in cands], dtype=np.float64)
        epss = np.array([c["eps"] for c in cands], dtype=np.float64)
        w0s = np.array([c["w0w1"] for c in cands], dtype=np.float64)

        min_nll = float(np.min(nlls))
        denom = max(min_nll, cal.nll_eps)
        log_w = -0.5 * cal.alpha_eff * np.log((nlls + cal.nll_eps) / (denom + cal.nll_eps))
        log_w -= float(np.max(log_w))
        w = np.exp(log_w)
        w /= float(np.sum(w))

        if cal.use_bayes_near_decision:
            best_idx = 0
            best_u = -1.0
            for i in range(len(cands)):
                near_mask = (
                    (np.abs(thetas - thetas[i]) <= 0.021)
                    & (np.abs(epss - epss[i]) <= 1.0001)
                    & (np.abs(w0s - w0s[i]) < 1e-6)
                )
                u = float(np.sum(w[near_mask])) + 1e-3 * float(w[i])
                if u > best_u:
                    best_u = u
                    best_idx = i
        else:
            best_idx = int(np.argmax(w))

        pt = float(thetas[best_idx])
        pe = float(epss[best_idx])
        pw = float(w0s[best_idx])
        ts = math.sqrt(float(np.sum(w * (thetas - pt) ** 2)) + cal.theta_floor ** 2)
        es = math.sqrt(float(np.sum(w * (epss - pe) ** 2)) + cal.eps_floor ** 2)
        ws = math.sqrt(float(np.sum(w * (w0s - pw) ** 2)) + cal.w0w1_floor ** 2)

        sub[rec["id"]] = {
            "id": rec["id"],
            "theta": pt,
            "eps": pe,
            "w0w1": pw,
            "theta_sigma": round(ts, 5),
            "eps_sigma": round(es, 4),
            "w0w1_sigma": round(ws, 4),
        }
    return sub


def calibrate_posterior_on_synthetic(
    raw_results: list[dict],
    answers: dict[str, dict],
) -> tuple[PosteriorCalibration, dict]:
    """Fit PosteriorCalibration on first half of synthetic items, verify on second half.

    Constrains `alpha_eff <= 22.0` to match the effective independent physical DOF
    of a 4-sector cascade map (preventing overconfident pixel-counting posteriors
    on near-noiseless profiles) with realistic minimum grid-resolution floors.
    """
    fit_res = [r for i, r in enumerate(raw_results) if i % 2 == 0]
    val_res = [r for i, r in enumerate(raw_results) if i % 2 == 1]
    fit_ans = {r["id"]: answers[r["id"]] for r in fit_res}
    val_ans = {r["id"]: answers[r["id"]] for r in val_res}

    best_cal = PosteriorCalibration(alpha_eff=18.0, theta_floor=0.004, eps_floor=0.15, w0w1_floor=0.01)
    best_obj = 1e9
    for alpha in (12.0, 15.0, 18.0):
        for t_fl in (0.004, 0.006, 0.010):
            for e_fl in (0.15, 0.25, 0.40):
                cal = PosteriorCalibration(
                    alpha_eff=alpha,
                    theta_floor=t_fl,
                    eps_floor=e_fl,
                    w0w1_floor=0.01,
                    use_bayes_near_decision=False,
                )
                sub = rescore_with_calibration(fit_res, cal)
                sc = score(sub, fit_ans)
                covs = [sc[l]["coverage_2sigma"] for l in ("easy", "medium", "hard") if l in sc]
                mean_cov = float(np.mean(covs))
                min_cov = float(np.min(covs))
                mean_ts = float(np.mean([r["theta_sigma"] for r in sub.values()]))
                mean_es = float(np.mean([r["eps_sigma"] for r in sub.values()]))
                cov_pen = 50.0 * max(0.0, 0.95 - mean_cov) ** 2 + 20.0 * max(0.0, 0.90 - min_cov) ** 2
                sharp_pen = (mean_ts / 0.02) + (mean_es / 1.0)
                # Gentle preference for physical DOF alpha_eff=18.0 on ties
                obj = cov_pen + 0.3 * sharp_pen + 1e-4 * abs(alpha - 18.0)
                if obj < best_obj:
                    best_obj = obj
                    best_cal = cal

    val_sub = rescore_with_calibration(val_res, best_cal)
    val_sc = score(val_sub, val_ans)
    full_sub = rescore_with_calibration(raw_results, best_cal)
    full_sc = score(full_sub, answers)
    val_stats = {
        "calibration": {
            "alpha_eff": best_cal.alpha_eff,
            "theta_floor": best_cal.theta_floor,
            "eps_floor": best_cal.eps_floor,
            "w0w1_floor": best_cal.w0w1_floor,
        },
        "synth_score": full_sc,
        "cal_val_score": val_sc,
        "cal_val_mean_theta_sigma": float(np.mean([r["theta_sigma"] for r in val_sub.values()])),
        "cal_val_mean_eps_sigma": float(np.mean([r["eps_sigma"] for r in val_sub.values()])),
        "cal_val_mean_w0w1_sigma": float(np.mean([r["w0w1_sigma"] for r in val_sub.values()])),
    }
    return best_cal, val_stats


def run_parallel(tasks: list[dict], workers: int, k_stage2: int, k_stage3: int) -> list[dict]:
    results: list[dict] = []
    t0 = time.time()
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(k_stage2, k_stage3),
    ) as ex:
        futs = {ex.submit(_solve_one_item, t): t["id"] for t in tasks}
        done = 0
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(f"  completed {done}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)
    results.sort(key=lambda r: r["id"])
    return results


def write_submission_csv(sub: dict[str, dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
    rows = [sub[k] for k in sorted(sub)]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def print_miss_summary(raw_results: list[dict], sub: dict[str, dict], answers: dict[str, dict]) -> list[dict]:
    misses = []
    by_prof = defaultdict(lambda: [0, 0, 0])
    for rec in raw_results:
        pid = rec["id"]
        a = answers[pid]
        s = sub[pid]
        dt = abs(float(s["theta"]) - float(a["theta"]))
        de = abs(float(s["eps"]) - float(a["eps"]))
        sw = abs(float(s["w0w1"]) - float(a["w0w1"])) < 1e-6
        ex = int(dt < 1e-6 and de < 1e-6 and sw)
        nr = int(dt <= 0.021 and de <= 1.0001 and sw)
        k = (a["level"], a.get("profile", "unknown"))
        by_prof[k][0] += 1
        by_prof[k][1] += ex
        by_prof[k][2] += nr
        if not ex:
            in_cands = any(c["name"] == a["cascade"] for c in rec["candidates"])
            misses.append({
                "id": pid,
                "level": a["level"],
                "profile": a.get("profile"),
                "true": a["cascade"],
                "pred": rec["map_cascade"],
                "near": bool(nr),
                "true_in_stage2": in_cands,
                "nll0": rec["candidates"][0]["final_nll"],
                "nll1": rec["candidates"][1]["final_nll"] if len(rec["candidates"]) > 1 else None,
            })
    print("\nBreakdown by (level, profile) [exact / near]:")
    for k in sorted(by_prof):
        n, ex, nr = by_prof[k]
        print(f"  {k[0]:7s} {k[1]:14s}: {ex:2d}/{n:2d} exact, {nr:2d}/{n:2d} near")
    print(f"\nNon-exact items ({len(misses)}):")
    for m in misses[:20]:
        print(f"  {m['id']} [{m['level']}/{m['profile']}] near={m['near']} in_s2={m['true_in_stage2']} "
              f"true={m['true']} pred={m['pred']} nll0={m['nll0']:.1f} nll1={m['nll1']:.1f}")
    return misses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synth", "dev", "test", "all"], default="synth")
    ap.add_argument("--n-synth-per-level", type=int, default=80)
    ap.add_argument("--seed", type=int, default=77777)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--k-stage2", type=int, default=14)
    ap.add_argument("--k-stage3", type=int, default=8)
    ap.add_argument("--cal-path", type=Path, default=Path("results/task2/calibration.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/task2"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cal = PosteriorCalibration()

    if args.mode in ("synth", "all"):
        print(f"=== Generating {args.n_synth_per_level * 3} synthetic pseudo-experiments (seed={args.seed}) ===", flush=True)
        tasks, answers = generate_synthetic_set(args.n_synth_per_level, args.seed)

        # Evaluate Baseline on exact same synthetic set for paired ablation
        print("Running Baseline on synthetic set...", flush=True)
        B = Baseline()
        base_sub = {}
        for t in tasks:
            p = B.predict(t["didv"], t["gate"])
            base_sub[t["id"]] = dict(id=t["id"], theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"])
        base_sc = score(base_sub, answers)
        print("\nBaseline on Synthetic Benchmark:")
        print(report(base_sc))

        print(f"\nRunning CascadeInverseSolver on synthetic set (workers={args.workers})...", flush=True)
        raw_res = run_parallel(tasks, args.workers, args.k_stage2, args.k_stage3)
        cal, cal_stats = calibrate_posterior_on_synthetic(raw_res, answers)
        sub = rescore_with_calibration(raw_res, cal)
        inv_sc = score(sub, answers)
        print("\nCascadeInverseSolver on Synthetic Benchmark (full):")
        print(report(inv_sc))
        print("\nCalibration held-out synthetic split-half check:")
        print(report(cal_stats["cal_val_score"]))
        print(f"Calibrated params: {cal_stats['calibration']}")
        print(f"Mean sigmas (cal-val): theta={cal_stats['cal_val_mean_theta_sigma']:.4f} deg, "
              f"eps={cal_stats['cal_val_mean_eps_sigma']:.3f}, w0w1={cal_stats['cal_val_mean_w0w1_sigma']:.4f}")
        misses = print_miss_summary(raw_res, sub, answers)

        args.cal_path.parent.mkdir(parents=True, exist_ok=True)
        args.cal_path.write_text(json.dumps(cal_stats, indent=2) + "\n")
        (args.out_dir / "synth_summary.json").write_text(json.dumps({
            "seed": args.seed,
            "n_per_level": args.n_synth_per_level,
            "baseline": base_sc,
            "inverse": inv_sc,
            "calibration": cal_stats,
            "misses": misses,
        }, indent=2) + "\n")
        (args.out_dir / "synth_raw.json").write_text(json.dumps(raw_res) + "\n")

        log_mlflow_run(
            run_name=f"task2_synth_n{len(tasks)}_s{args.seed}",
            params={
                "split": "synthetic",
                "seed": args.seed,
                "n_items": len(tasks),
                "k_stage2": args.k_stage2,
                "k_stage3": args.k_stage3,
                **cal_stats["calibration"],
            },
            metrics={
                "baseline_overall": base_sc["overall"],
                "inverse_overall": inv_sc["overall"],
                "inverse_easy_exact": inv_sc["easy"]["exact"],
                "inverse_medium_exact": inv_sc["medium"]["exact"],
                "inverse_hard_exact": inv_sc["hard"]["exact"],
                "inverse_easy_near": inv_sc["easy"]["near"],
                "inverse_medium_near": inv_sc["medium"]["near"],
                "inverse_hard_near": inv_sc["hard"]["near"],
                "cal_val_cov2s_easy": cal_stats["cal_val_score"]["easy"]["coverage_2sigma"],
                "cal_val_cov2s_medium": cal_stats["cal_val_score"]["medium"]["coverage_2sigma"],
                "cal_val_cov2s_hard": cal_stats["cal_val_score"]["hard"]["coverage_2sigma"],
            },
        )

    if args.cal_path.exists():
        c = json.loads(args.cal_path.read_text())["calibration"]
        cal = PosteriorCalibration(
            alpha_eff=c["alpha_eff"],
            theta_floor=c["theta_floor"],
            eps_floor=c["eps_floor"],
            w0w1_floor=c["w0w1_floor"],
        )

    if args.mode in ("dev", "all"):
        print("\n=== Evaluating locked model on HELD-OUT dev split (60 items) ===", flush=True)
        dev_ids = ch.pseudo_ids("dev")
        dev_ans = ch.dev_answers()
        tasks = []
        for pid in dev_ids:
            pe = ch.load_pseudo(pid, "dev")
            sp = pe["meta"].get("setpoint", {})
            tasks.append({
                "id": pid,
                "level": pe["meta"]["level"],
                "profile": dev_ans[pid]["profile"],
                "bias": pe["bias"],
                "gate": pe["gate"],
                "didv": pe["didv"],
                "current": pe["current"],
                "v_set": sp.get("V_set", -75.0),
                "i_set": sp.get("I_set", -0.55),
            })
        raw_dev = run_parallel(tasks, args.workers, args.k_stage2, args.k_stage3)
        sub_dev = rescore_with_calibration(raw_dev, cal)
        dev_sc = score(sub_dev, dev_ans)
        print("\nCascadeInverseSolver on HELD-OUT dev:")
        print(report(dev_sc))
        misses_dev = print_miss_summary(raw_dev, sub_dev, dev_ans)
        write_submission_csv(sub_dev, Path("submissions/dev_predictions.csv"))
        (args.out_dir / "dev_summary.json").write_text(json.dumps({
            "score": dev_sc,
            "calibration": cal.__dict__,
            "misses": misses_dev,
            "mean_theta_sigma": float(np.mean([r["theta_sigma"] for r in sub_dev.values()])),
            "mean_eps_sigma": float(np.mean([r["eps_sigma"] for r in sub_dev.values()])),
            "mean_w0w1_sigma": float(np.mean([r["w0w1_sigma"] for r in sub_dev.values()])),
        }, indent=2) + "\n")
        (args.out_dir / "dev_raw.json").write_text(json.dumps(raw_dev) + "\n")

        log_mlflow_run(
            run_name="task2_heldout_dev",
            params={"split": "dev", "k_stage2": args.k_stage2, "k_stage3": args.k_stage3, **cal.__dict__},
            metrics={
                "overall": dev_sc["overall"],
                "easy_exact": dev_sc["easy"]["exact"],
                "medium_exact": dev_sc["medium"]["exact"],
                "hard_exact": dev_sc["hard"]["exact"],
                "easy_near": dev_sc["easy"]["near"],
                "medium_near": dev_sc["medium"]["near"],
                "hard_near": dev_sc["hard"]["near"],
                "easy_cov2s": dev_sc["easy"]["coverage_2sigma"],
                "medium_cov2s": dev_sc["medium"]["coverage_2sigma"],
                "hard_cov2s": dev_sc["hard"]["coverage_2sigma"],
            },
        )

    if args.mode in ("test", "all"):
        print("\n=== Generating predictions on TEST split (240 items) ===", flush=True)
        test_ids = ch.pseudo_ids("test")
        tasks = []
        for pid in test_ids:
            pe = ch.load_pseudo(pid, "test")
            sp = pe["meta"].get("setpoint", {})
            tasks.append({
                "id": pid,
                "level": pe["meta"]["level"],
                "bias": pe["bias"],
                "gate": pe["gate"],
                "didv": pe["didv"],
                "current": pe["current"],
                "v_set": sp.get("V_set", -75.0),
                "i_set": sp.get("I_set", -0.55),
            })
        raw_test = run_parallel(tasks, args.workers, args.k_stage2, args.k_stage3)
        sub_test = rescore_with_calibration(raw_test, cal)
        write_submission_csv(sub_test, Path("submissions/submission.csv"))
        (args.out_dir / "test_raw.json").write_text(json.dumps(raw_test) + "\n")
        print(f"Wrote {len(sub_test)} test predictions to submissions/submission.csv")
        # Summary diagnostics on test predictions
        for lev in ("easy", "medium", "hard"):
            ids_l = [r["id"] for r in raw_test if r["level"] == lev]
            ts = [sub_test[i]["theta_sigma"] for i in ids_l]
            es = [sub_test[i]["eps_sigma"] for i in ids_l]
            nll_ratios = [
                r["candidates"][1]["final_nll"] / max(r["candidates"][0]["final_nll"], 1e-6)
                for r in raw_test if r["level"] == lev and len(r["candidates"]) > 1
            ]
            print(f"  test {lev:6s} (n={len(ids_l)}): median nll1/nll0={np.median(nll_ratios):.2f}x, "
                  f"mean theta_sigma={np.mean(ts):.4f} deg, mean eps_sigma={np.mean(es):.3f}")


if __name__ == "__main__":
    main()
