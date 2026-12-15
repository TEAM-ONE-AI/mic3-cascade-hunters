"""Task 3: Strict blind real-experiment fitting, QMC solver-bias calibration, and unblinding.

Protocol:
1. Run blind IPT inverse solver on CT-QMC reference cascades (`cascade_plot_2/3/5/6`)
   to quantitatively calibrate IPT-vs-CT-QMC parameter bias, strain bias, and K-IVC order bias.
2. Run strictly blind fits (NEVER touching `twist_angle_deg`) on real STM / tunneling panels
   (`wong2020`, `oh2021`, `choi2021natphys`, `zhang2026`, `xiao2026`), including full-map,
   electron-side (nu > 0), and hole-side (nu < 0) fits across all 86 IPT cascades.
3. Save all blind fits to `results/task3/blind_fits.json`.
4. ONLY AFTER saving blind results, run `unblind_comparison` to test blind theta predictions
   against authors' measured `twist_angle_deg` as a genuine out-of-sample check.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from mic3.blind_fit import fit_map_blind, load_experiment_blind, unblind_comparison
from mic3.forward_fast import CascadeBank
from mic3.mlflow_utils import log_mlflow_run
from mic3.qmc import load_qmc_cascade

_BANK: CascadeBank | None = None


def _init_worker() -> None:
    global _BANK
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    _BANK = CascadeBank()


def _run_blind_job(job: dict[str, Any]) -> dict[str, Any]:
    assert _BANK is not None
    t0 = time.time()
    kind = job["kind"]
    if kind == "qmc":
        qc = load_qmc_cascade(job["qmc_name"])
        sel_w = np.abs(qc.w) <= 75.0
        sel_n = (qc.nu >= -3.75) & (qc.nu <= 3.75)
        w = qc.w[sel_w]
        nu = qc.nu[sel_n]
        A = qc.A[np.ix_(sel_w, sel_n)]
        # Subsample dense QMC grids moderately (~110 cols, <=180 w pts)
        if len(nu) > 130:
            s = max(1, len(nu) // 100)
            nu = nu[::s].copy()
            A = A[:, ::s].copy()
        if len(w) > 200:
            s = max(1, len(w) // 160)
            w = w[::s].copy()
            A = A[::s, :].copy()
        out = fit_map_blind(
            A, w, nu,
            v_cnp_nom=0.0, dv_nom=1.0, bank=_BANK,
            label=job["label"], side=job.get("side", "full"),
            score_all_86=True, dv_rel_bound=0.18, de0_bound=6.0,
        )
        out["kind"] = "qmc"
        out["qmc_name"] = job["qmc_name"]
        out["qmc_meta"] = qc.meta
        out["elapsed_s"] = round(time.time() - t0, 2)
        return out

    # Real experiment (strictly blind)
    exp = load_experiment_blind(job["dataset"], job["panel"])
    out = fit_map_blind(
        exp["didv"], exp["bias"], exp["gate"],
        v_cnp_nom=exp["v_cnp_nom"], dv_nom=exp["dv_nom"], bank=_BANK,
        label=job["label"], side=job.get("side", "full"),
        score_all_86=True,
        dv_rel_bound=job.get("dv_rel_bound", 0.22),
        de0_bound=job.get("de0_bound", 8.0),
    )
    out["kind"] = "experiment"
    out["dataset"] = job["dataset"]
    out["panel"] = job["panel"]
    out["temperature_K"] = exp["temperature_K"]
    out["v_cnp_nom"] = exp["v_cnp_nom"]
    out["dv_nom"] = exp["dv_nom"]
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, default=Path("results/task3"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, Any]] = [
        # Part A: CT-QMC solver-bias, strain, order, and temperature controls
        {"kind": "qmc", "qmc_name": "cascade_plot_2", "label": "qmc_thf_0strain_11.6K", "side": "full"},
        {"kind": "qmc", "qmc_name": "cascade_plot_3", "label": "qmc_thf_0.15strain_11.6K", "side": "full"},
        {"kind": "qmc", "qmc_name": "cascade_plot_5", "label": "qmc_thf_kivc_5.8K", "side": "full"},
        {"kind": "qmc", "qmc_name": "cascade_plot_6", "label": "qmc_thf_0strain_46.4K", "side": "full"},
        {"kind": "qmc", "qmc_name": "cascade_plot_1", "label": "qmc_8band_5.8K", "side": "full"},
        # Part B: Real experiments (strictly blind!)
        {"kind": "experiment", "dataset": "wong2020", "panel": "fig1c_low_res", "label": "wong2020_fig1c_low_full", "side": "full"},
        {"kind": "experiment", "dataset": "wong2020", "panel": "fig1c_low_res", "label": "wong2020_fig1c_low_elec", "side": "electron"},
        {"kind": "experiment", "dataset": "wong2020", "panel": "fig1c_low_res", "label": "wong2020_fig1c_low_hole", "side": "hole"},
        {"kind": "experiment", "dataset": "wong2020", "panel": "fig1c_high_res", "label": "wong2020_fig1c_high_hole", "side": "full"},
        {"kind": "experiment", "dataset": "wong2020", "panel": "fig3a", "label": "wong2020_fig3a_full", "side": "full"},
        {"kind": "experiment", "dataset": "wong2020", "panel": "fig3b", "label": "wong2020_fig3b_full", "side": "full"},
        {"kind": "experiment", "dataset": "oh2021", "panel": "fig1c", "label": "oh2021_fig1c_full", "side": "full"},
        {"kind": "experiment", "dataset": "oh2021", "panel": "fig1c", "label": "oh2021_fig1c_elec", "side": "electron"},
        {"kind": "experiment", "dataset": "oh2021", "panel": "fig1c", "label": "oh2021_fig1c_hole", "side": "hole"},
        {"kind": "experiment", "dataset": "oh2021", "panel": "fig1d", "label": "oh2021_fig1d_full", "side": "full"},
        {"kind": "experiment", "dataset": "choi2021natphys", "panel": "fig4a", "label": "choi2021_fig4a_full", "side": "full"},
        {"kind": "experiment", "dataset": "choi2021natphys", "panel": "fig4a", "label": "choi2021_fig4a_elec", "side": "electron"},
        {"kind": "experiment", "dataset": "choi2021natphys", "panel": "fig4a", "label": "choi2021_fig4a_hole", "side": "hole"},
        {"kind": "experiment", "dataset": "zhang2026", "panel": "fig1b", "label": "zhang2026_fig1b_full", "side": "full"},
        {"kind": "experiment", "dataset": "xiao2026", "panel": "fig4a", "label": "xiao2026_fig4a_full", "side": "full"},
        {"kind": "experiment", "dataset": "xiao2026", "panel": "fig4b", "label": "xiao2026_fig4b_full", "side": "full"},
    ]

    print(f"=== Running {len(jobs)} strictly blind Task 3 fits (all 86 IPT cascades each) ===", flush=True)
    t0 = time.time()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futs = {ex.submit(_run_blind_job, j): j["label"] for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            s = r.get("summary", {})
            print(
                f"  done {r['label']:28s} -> {r.get('map_cascade','?'):22s} "
                f"th={s.get('map_theta')} (mean={s.get('posterior_mean_theta')}±{s.get('posterior_std_theta')}, quad={s.get('quad_offgrid_theta')}) "
                f"eps={s.get('map_eps')} (mean={s.get('posterior_mean_eps')}, quad={s.get('quad_offgrid_eps')}) "
                f"w={s.get('map_w0w1')} r={r.get('warped_pearson_r')} ({r.get('elapsed_s')}s)",
                flush=True,
            )

    order = {j["label"]: i for i, j in enumerate(jobs)}
    results.sort(key=lambda r: order.get(r["label"], 999))
    print(f"All {len(results)} blind fits finished in {time.time() - t0:.1f}s", flush=True)

    # Save FULL blind results BEFORE unblinding!
    qmc_results = [r for r in results if r["kind"] == "qmc"]
    exp_results = [r for r in results if r["kind"] == "experiment"]
    (args.out_dir / "qmc_bias_fits.json").write_text(json.dumps(qmc_results, indent=2) + "\n")
    (args.out_dir / "blind_fits.json").write_text(json.dumps(exp_results, indent=2) + "\n")

    # POST-FIT UNBLINDING (strictly after blind fits are written to disk)
    print("\n=== POST-FIT UNBLINDING: Blind Fits vs Authors' twist_angle_deg ===")
    unblind = unblind_comparison(exp_results)
    (args.out_dir / "unblind_comparison.json").write_text(json.dumps(unblind, indent=2) + "\n")
    print(f"{'dataset/panel':28s} {'side':8s} {'authors_th':>10s} {'blind_MAP':>10s} {'blind_mean':>12s} {'dth_mean':>9s} {'eps':>5s} {'w0w1':>5s} {'r':>6s}")
    for u in unblind:
        dp = f"{u['dataset']}/{u['panel']}"
        at = str(u["authors_twist_angle_deg"])
        dt = "-" if u["delta_theta_mean_deg"] is None else f"{u['delta_theta_mean_deg']:+.4f}"
        print(
            f"{dp:28s} {u['side']:8s} {at:>10s} {u['blind_map_theta_deg']:10.3f} "
            f"{u['blind_mean_theta_deg']:6.3f}±{u['blind_std_theta_deg']:.3f} {dt:>9s} "
            f"{u['blind_map_eps']:5.1f} {u['blind_map_w0w1']:5.2f} {u['warped_pearson_r']:6.3f}"
        )

    # Log summary metrics to MLflow
    full_unblind = [u for u in unblind if u["side"] == "full" and u["delta_theta_mean_deg"] is not None]
    metrics = {}
    if full_unblind:
        metrics["mean_abs_dtheta_deg"] = float(np.mean([abs(u["delta_theta_mean_deg"]) for u in full_unblind]))
        metrics["mean_warped_r"] = float(np.mean([u["warped_pearson_r"] for u in full_unblind]))
    log_mlflow_run(
        run_name="task3_blind_real_and_qmc",
        params={"n_qmc": len(qmc_results), "n_exp_fits": len(exp_results), "score_all_86": True},
        metrics=metrics,
    )


if __name__ == "__main__":
    main()
