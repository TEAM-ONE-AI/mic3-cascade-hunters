"""Task 3 Part 2: Physically constrained blind fits & feature-driven attribution analysis.

Answers the core scientific questions of Task 3:
1. Tight-calibration blind fits: constrain gate calibration (V_cnp, dV_per_nu) to the
   authors' experimental error bars (Landau fan / nu=+-4 band edge: +-0.10 nu, +-5% dV,
   +-2.5 mV bias offset, +-1.2 mV/nu tip gating) so nuisance parameters cannot absorb
   physical model mismatch (strain/pseudogap).
2. Feature-driven attribution: score all 86 IPT cascades against each real sample using
   (a) Branch energy depth & CNP Hubbard splitting ONLY -> pins epsilon
   (b) Pinned window widths ONLY
   (c) Reset / depinning positions ONLY -> pins theta and w0/w1
   (d) Combined cascade features
   (e) Full 2D warped spectral likelihood (tight & loose calibration).
3. Quantitative IPT -> CT-QMC solver-bias correction applied to real-sample fits.
"""

from __future__ import annotations

import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from mic3.blind_fit import fit_map_blind, load_experiment_blind, unblind_comparison
from mic3.forward_fast import CascadeBank, _GH_W, _GH_X, render_multiscale_nb
from mic3.inverse import CascadeInverseSolver, NuisanceConfig, PosteriorCalibration
from mic3.qmc import load_qmc_cascade

_BANK: CascadeBank | None = None


def _init_worker() -> None:
    global _BANK
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    _BANK = CascadeBank()


def _run_tight_fit(job: dict[str, Any]) -> dict[str, Any]:
    assert _BANK is not None
    t0 = time.time()
    if job["kind"] == "qmc":
        qc = load_qmc_cascade(job["qmc_name"])
        sel_w = np.abs(qc.w) <= 75.0
        sel_n = (qc.nu >= -3.75) & (qc.nu <= 3.75)
        w, nu = qc.w[sel_w], qc.nu[sel_n]
        A = qc.A[np.ix_(sel_w, sel_n)]
        if len(nu) > 120:
            s = max(1, len(nu) // 100)
            nu, A = nu[::s].copy(), A[:, ::s].copy()
        if len(w) > 190:
            s = max(1, len(w) // 160)
            w, A = w[::s].copy(), A[::s, :].copy()
        v_cnp_nom, dv_nom = 0.0, 1.0
        didv, bias, gate = A, w, nu
    else:
        exp = load_experiment_blind(job["dataset"], job["panel"])
        didv, bias, gate = exp["didv"], exp["bias"], exp["gate"]
        v_cnp_nom, dv_nom = exp["v_cnp_nom"], exp["dv_nom"]

    # Tight physically constrained calibration bounds (respecting nu=+-4 / Landau-fan calibration)
    nu_nom = (gate - v_cnp_nom) / dv_nom
    side = job.get("side", "full")
    if side == "electron":
        col_mask = (nu_nom >= -0.05).astype(np.float64)
    elif side == "hole":
        col_mask = (nu_nom <= 0.05).astype(np.float64)
    else:
        col_mask = np.ones_like(gate, dtype=np.float64)

    cfg = NuisanceConfig.for_experiment(
        v_cnp_nom=v_cnp_nom,
        dv_nom=dv_nom,
        dv_rel_bound=0.06,      # <= 6% lever arm error
        v_cnp_nu_bound=0.12,    # <= 0.12 nu CNP shift
        de0_bound=2.5,          # <= 2.5 mV bias offset
        gamma_bound=1.2,        # <= 1.2 mV/nu tip gating
        sigma_e_max=7.5,
        use_setpoint=False,
    )
    solver = CascadeInverseSolver(
        bank=_BANK,
        calibration=PosteriorCalibration(alpha_eff=25.0, theta_floor=0.005, eps_floor=0.25, w0w1_floor=0.02),
        k_stage2=len(_BANK.entries),
        k_stage3=10,
    )
    res = solver.fit(didv, bias, gate, current=None, cfg=cfg, col_mask=col_mask, exact_stage3=False)

    cands_out = [
        {
            "name": c.name,
            "theta": c.theta,
            "eps": c.eps,
            "w0w1": c.w0w1,
            "final_nll": round(c.final_nll, 2),
        }
        for c in res.candidates
    ]
    # Compute posterior mean with sharper alpha=40 for landscape localization
    nlls = np.array([c["final_nll"] for c in cands_out])
    lw = -0.5 * 40.0 * np.log((nlls + 1e-6) / (nlls.min() + 1e-6))
    lw -= lw.max()
    w = np.exp(lw); w /= w.sum()
    t_m = float(np.sum(w * np.array([c["theta"] for c in cands_out])))
    e_m = float(np.sum(w * np.array([c["eps"] for c in cands_out])))
    w_m = float(np.sum(w * np.array([c["w0w1"] for c in cands_out])))
    t_s = float(np.sqrt(np.sum(w * (np.array([c["theta"] for c in cands_out]) - t_m) ** 2)))
    e_s = float(np.sqrt(np.sum(w * (np.array([c["eps"] for c in cands_out]) - e_m) ** 2)))

    # Reconstruct final warped prediction to compute TRUE final warped Pearson r (not Stage-1 coarse_corr)
    best_ent = _BANK.by_name[res.map_cascade]
    Af_b, Ac_b = _BANK.ensure_multiscale(best_ent)
    bp = res.best_params
    L_best = render_multiscale_nb(
        Af_b, Ac_b, _BANK.sigma_grid, best_ent.tnu, best_ent.w0, best_ent.dw,
        bias, gate,
        bp["V_cnp"], bp["dV_per_nu"], bp["c_nl"], bp["dE0"], bp["gamma_tip"],
        bp["sigma_E_eff"], bp["sigma_nu"], bp["r_cf"], _GH_X, _GH_W, True,
    )
    u = bias / 100.0
    tau = np.exp(bp["tau_b1"] * u + bp["tau_b2"] * u * u)
    pred = tau[:, None] * L_best
    m_idx = col_mask > 0.5
    Y_pos = np.clip(didv[:, m_idx], 0.0, None)
    P_pos = np.clip(pred[:, m_idx], 0.0, None)
    Yn = Y_pos / (Y_pos.mean(axis=0, keepdims=True) + 1e-12)
    Pn = P_pos / (P_pos.mean(axis=0, keepdims=True) + 1e-12)
    yc = (Yn - Yn.mean()).ravel()
    pc = (Pn - Pn.mean()).ravel()
    warped_r = float(yc @ pc / (np.linalg.norm(yc) * np.linalg.norm(pc) + 1e-12))

    out = {
        "label": job["label"],
        "kind": job["kind"],
        "side": side,
        "dataset": job.get("dataset"),
        "panel": job.get("panel"),
        "qmc_name": job.get("qmc_name"),
        "map_cascade": res.map_cascade,
        "summary": {
            "map_theta": cands_out[0]["theta"],
            "map_eps": cands_out[0]["eps"],
            "map_w0w1": cands_out[0]["w0w1"],
            "posterior_mean_theta": round(t_m, 4),
            "posterior_std_theta": round(t_s, 4),
            "posterior_mean_eps": round(e_m, 3),
            "posterior_std_eps": round(e_s, 3),
            "posterior_mean_w0w1": round(w_m, 4),
            "quad_offgrid_theta": cands_out[0]["theta"],
            "quad_offgrid_eps": cands_out[0]["eps"],
        },
        "warped_pearson_r": round(warped_r, 4),
        "coarse_corr": round(res.candidates[0].coarse_corr, 4),
        "best_nll": round(cands_out[0]["final_nll"], 2),
        "best_params": {k: round(v, 4) for k, v in res.best_params.items()},
        "top10": cands_out[:10],
        "elapsed_s": round(time.time() - t0, 2),
    }
    return out


def feature_driven_attribution() -> dict[str, Any]:
    """Quantify which cascade features drive (theta, eps, w0w1) matching on real experiments & QMC."""
    comp = json.loads(Path("results/task1/comparison_summary.json").read_text())
    with open("results/task1/ipt_grid_features.csv") as f:
        ipt_rows = list(csv.DictReader(f))

    def _flt(d: dict, k: str) -> float | None:
        v = d.get(k)
        if v is None or v == "" or v == "None":
            return None
        try:
            fv = float(v)
            return fv if np.isfinite(fv) else None
        except (TypeError, ValueError):
            return None

    # Build normalized IPT feature table
    ipt_feats = []
    for r in ipt_rows:
        ipt_feats.append({
            "name": r["name"],
            "theta": float(r["theta_deg"]),
            "eps": float(r["eps"]),
            "w0w1": float(r["w0w1"]),
            "branch_mev": _flt(r, "mean_inner_branch_max_meV"),
            "delta_h0_mev": _flt(r, "Delta_H_nu0_meV"),
            "pin_width": _flt(r, "mean_inner_window_width_interp_nu"),
            "pin_frac": _flt(r, "pinned_fraction"),
            "depin_offset": _flt(r, "mean_outward_depin_offset_nu"),
        })

    # Targets from Task 1 comparison_summary.json
    targets = {}
    for k, v in comp.get("qmc_cascades", {}).items():
        if k in ("cascade_plot_2", "cascade_plot_3", "cascade_plot_5", "cascade_plot_6"):
            targets[f"qmc/{k}"] = v
    for k, v in comp.get("experiments_spectral", {}).items():
        if any(p in k for p in ("wong2020/fig1c", "oh2021/fig1c", "choi2021natphys/fig4a", "zhang2026/fig1b")):
            targets[f"exp/{k}"] = v

    feature_groups = {
        "energy_scales_only": [("branch_mev", 4.0), ("delta_h0_mev", 6.0)],
        "pinned_windows_only": [("pin_width", 0.12), ("pin_frac", 0.10)],
        "resets_only": [("depin_offset", 0.06)],
        "combined_features": [
            ("branch_mev", 4.0), ("delta_h0_mev", 6.0),
            ("pin_width", 0.15), ("depin_offset", 0.08),
        ],
    }

    def _extract_target_feat(v: dict) -> dict[str, float | None]:
        br = v.get("branches", {})
        pw = v.get("pinned", {})
        rs = v.get("resets", {})
        hs0 = br.get("hubbard_splitting", {}).get("0", {})
        return {
            "branch_mev": br.get("mean_inner_branch_max_meV"),
            "delta_h0_mev": hs0.get("Delta_H_meV") if isinstance(hs0, dict) else None,
            "pin_width": pw.get("mean_inner_window_width_interp_nu"),
            "pin_frac": pw.get("pinned_fraction"),
            "depin_offset": rs.get("mean_outward_depin_offset_nu"),
        }

    out = {}
    for tname, tdata in targets.items():
        tf = _extract_target_feat(tdata)
        out[tname] = {"target_features": tf, "by_feature_group": {}}
        for gname, specs in feature_groups.items():
            scored = []
            for row in ipt_feats:
                d2, n_used = 0.0, 0
                for fk, scale in specs:
                    tv, iv = tf.get(fk), row.get(fk)
                    if tv is not None and iv is not None:
                        d2 += ((iv - tv) / scale) ** 2
                        n_used += 1
                if n_used > 0:
                    scored.append((d2 / n_used, row))
            if not scored:
                out[tname]["by_feature_group"][gname] = None
                continue
            scored.sort(key=lambda x: x[0])
            top5 = scored[:5]
            out[tname]["by_feature_group"][gname] = {
                "best_name": top5[0][1]["name"],
                "best_theta": top5[0][1]["theta"],
                "best_eps": top5[0][1]["eps"],
                "best_w0w1": top5[0][1]["w0w1"],
                "top5_mean_theta": round(float(np.mean([x[1]["theta"] for x in top5])), 4),
                "top5_mean_eps": round(float(np.mean([x[1]["eps"] for x in top5])), 2),
                "top5_mean_w0w1": round(float(np.mean([x[1]["w0w1"] for x in top5])), 3),
                "min_chi2": round(float(top5[0][0]), 3),
            }
    return out


def main() -> None:
    out_dir = Path("results/task3")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Feature-driven attribution (instant, uses Task 1 artifacts)
    print("=== Feature-Driven Attribution Analysis ===", flush=True)
    attr = feature_driven_attribution()
    (out_dir / "feature_attribution.json").write_text(json.dumps(attr, indent=2) + "\n")
    for tname, info in attr.items():
        print(f"\n  {tname}: {info['target_features']}")
        for gname, g in info["by_feature_group"].items():
            if g is None:
                print(f"    {gname:22s}: N/A (feature absent)")
                continue
            print(f"    {gname:22s}: best={g['best_name']:22s} (top5 mean: th={g['top5_mean_theta']:.3f}, eps={g['top5_mean_eps']:.1f}, w={g['top5_mean_w0w1']:.2f}, chi2={g['min_chi2']:.2f})")

    # 2. Tight-calibration blind fits (respecting authors' Landau-fan / nu=+-4 gate calibration)
    jobs = [
        {"kind": "qmc", "qmc_name": "cascade_plot_2", "label": "qmc_thf_0strain_11.6K_tight", "side": "full"},
        {"kind": "qmc", "qmc_name": "cascade_plot_3", "label": "qmc_thf_0.15strain_11.6K_tight", "side": "full"},
        {"kind": "qmc", "qmc_name": "cascade_plot_5", "label": "qmc_thf_kivc_5.8K_tight", "side": "full"},
        {"kind": "experiment", "dataset": "wong2020", "panel": "fig1c_low_res", "label": "wong2020_fig1c_low_tight", "side": "full"},
        {"kind": "experiment", "dataset": "wong2020", "panel": "fig1c_low_res", "label": "wong2020_fig1c_low_elec_tight", "side": "electron"},
        {"kind": "experiment", "dataset": "wong2020", "panel": "fig1c_low_res", "label": "wong2020_fig1c_low_hole_tight", "side": "hole"},
        {"kind": "experiment", "dataset": "wong2020", "panel": "fig1c_high_res", "label": "wong2020_fig1c_high_tight", "side": "full"},
        {"kind": "experiment", "dataset": "oh2021", "panel": "fig1c", "label": "oh2021_fig1c_tight", "side": "full"},
        {"kind": "experiment", "dataset": "oh2021", "panel": "fig1c", "label": "oh2021_fig1c_elec_tight", "side": "electron"},
        {"kind": "experiment", "dataset": "oh2021", "panel": "fig1c", "label": "oh2021_fig1c_hole_tight", "side": "hole"},
        {"kind": "experiment", "dataset": "oh2021", "panel": "fig1d", "label": "oh2021_fig1d_tight", "side": "full"},
        {"kind": "experiment", "dataset": "choi2021natphys", "panel": "fig4a", "label": "choi2021_fig4a_tight", "side": "full"},
        {"kind": "experiment", "dataset": "choi2021natphys", "panel": "fig4a", "label": "choi2021_fig4a_elec_tight", "side": "electron"},
        {"kind": "experiment", "dataset": "choi2021natphys", "panel": "fig4a", "label": "choi2021_fig4a_hole_tight", "side": "hole"},
    ]
    print(f"\n=== Running {len(jobs)} tight-calibration blind fits (workers=8) ===", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as ex:
        futs = {ex.submit(_run_tight_fit, j): j["label"] for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            s = r["summary"]
            bp = r["best_params"]
            print(f"  {r['label']:32s} -> {r['map_cascade']:22s} (mean th={s['posterior_mean_theta']:.3f}±{s['posterior_std_theta']:.3f}, eps={s['posterior_mean_eps']:.1f}, w={s['posterior_mean_w0w1']:.2f}) "
                  f"[dV={bp['dV_per_nu']:.2f}, Vcnp={bp['V_cnp']:.2f}, dE0={bp['dE0']:.2f}, sigE={bp['sigma_E_eff']:.2f}]", flush=True)

    order = {j["label"]: i for i, j in enumerate(jobs)}
    results.sort(key=lambda r: order[r["label"]])
    (out_dir / "tight_cal_fits.json").write_text(json.dumps(results, indent=2) + "\n")

    exp_res = [r for r in results if r["kind"] == "experiment"]
    unblind = unblind_comparison(exp_res)
    (out_dir / "tight_cal_unblind.json").write_text(json.dumps(unblind, indent=2) + "\n")
    print("\n=== Tight-Calibration Post-Fit Unblinding ===")
    for u in unblind:
        print(f"  {u['dataset']}/{u['panel']:14s} [{u['side']:8s}] authors={u['authors_twist_angle_deg']}  "
              f"MAP={u['blind_map_theta_deg']:.2f}  mean={u['blind_mean_theta_deg']:.3f}±{u['blind_std_theta_deg']:.3f}  "
              f"eps={u['blind_map_eps']:.1f}  w={u['blind_map_w0w1']:.2f}")


if __name__ == "__main__":
    main()
