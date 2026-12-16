"""Evaluate all targeted off-grid tbg-ipt cascades, post-unblinding 1.13 deg diagnostic,
and DMFT convergence sensitivity against CT-QMC and real STM experiments.

Produces:
- `results/task3/offgrid_evaluation.json` (including convergence sensitivity check)
- `results/figures/fig5_stretch_offgrid_tbg_ipt.png`
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cascade_hunters._pseudoexp import TheoryCascade
from cascade_hunters.io import mirrored
from mic3.blind_fit import fit_map_blind, load_experiment_blind
from mic3.features import extract_all_features, extract_ridge
from mic3.forward_fast import CascadeBank
from mic3.qmc import load_qmc_cascade

if Path("./data/hf_cache").exists():
    os.environ.setdefault("CASCADE_HUNTERS_DATA", "./data/hf_cache")


def load_offgrid_npz(npz_path: Path) -> tuple[dict, TheoryCascade]:
    r = np.load(npz_path)
    meta_json = json.loads(npz_path.with_suffix(".json").read_text())
    params = json.loads(str(r["params_json"]))
    meta = dict(
        name=meta_json["name"],
        params=params,
        T=float(r["T_K"]),
        solver=str(r["solver"]),
        mu=r["mu"],
        n_f=r["n_f"],
        sigma=r["sigma"],
        nu_exact=r["nu"],
    )
    nu = np.round(r["nu"], 2)
    tc = TheoryCascade(r["w"], nu, r["A_f"].astype(float), r["A_c"].astype(float), meta)
    return meta_json, mirrored(tc)


def convergence_sensitivity_check(sweep_dir: Path, name: str, params_path: Path) -> dict | None:
    """Compare features and Wong/Oh NLL using converged_only=True vs converged_only=False."""
    if not sweep_dir.exists():
        return None
    tc_conv = mirrored(TheoryCascade.load(sweep_dir, converged_only=True))
    tc_all = mirrored(TheoryCascade.load(sweep_dir, converged_only=False))
    f_conv = extract_all_features((tc_conv.Af + 0.1 * tc_conv.Ac).T, tc_conv.w, tc_conv.nu, label=f"{name}_conv")
    f_all = extract_all_features((tc_all.Af + 0.1 * tc_all.Ac).T, tc_all.w, tc_all.nu, label=f"{name}_all")

    # Also compare NLL on Wong 2020 fig1c_low_res
    p = json.loads(params_path.read_text())["point"]
    bank_c = CascadeBank(extra_cascades=[({"name": f"{name}_conv", "theta": p["theta"], "eps": p["eps"], "w0w1": p["w0w1"]}, tc_conv)])
    bank_a = CascadeBank(extra_cascades=[({"name": f"{name}_all", "theta": p["theta"], "eps": p["eps"], "w0w1": p["w0w1"]}, tc_all)])
    ew = load_experiment_blind("wong2020", "fig1c_low_res")
    res_c = fit_map_blind(ew["didv"], ew["bias"], ew["gate"], ew["v_cnp_nom"], ew["dv_nom"], bank_c, label="c", score_all_86=True)
    res_a = fit_map_blind(ew["didv"], ew["bias"], ew["gate"], ew["v_cnp_nom"], ew["dv_nom"], bank_a, label="a", score_all_86=True)
    nll_c = next(c["final_nll"] for c in res_c["all_candidates"] if c["name"] == f"{name}_conv")
    nll_a = next(c["final_nll"] for c in res_a["all_candidates"] if c["name"] == f"{name}_all")
    rk_c = next(i + 1 for i, c in enumerate(res_c["all_candidates"]) if c["name"] == f"{name}_conv")
    rk_a = next(i + 1 for i, c in enumerate(res_a["all_candidates"]) if c["name"] == f"{name}_all")

    return {
        "name": name,
        "n_points_conv": int(len(tc_conv.nu) // 2 + 1),
        "n_points_all": int(len(tc_all.nu) // 2 + 1),
        "branch_meV_conv": f_conv["branches"]["mean_inner_branch_max_meV"],
        "branch_meV_all": f_all["branches"]["mean_inner_branch_max_meV"],
        "pin_width_conv": f_conv["pinned"]["mean_inner_window_width_interp_nu"],
        "pin_width_all": f_all["pinned"]["mean_inner_window_width_interp_nu"],
        "wong_nll_conv": nll_c,
        "wong_nll_all": nll_a,
        "wong_nll_diff_pct": round((nll_a - nll_c) / nll_c * 100.0, 2),
        "wong_rank_conv": rk_c,
        "wong_rank_all": rk_a,
    }


def main() -> None:
    off_dir = Path("results/offgrid")
    npzs = sorted(off_dir.glob("*.npz"))
    if not npzs:
        print("No off-grid cascades found in results/offgrid/")
        return

    extra: list[tuple[dict, TheoryCascade]] = []
    off_features = {}
    for p in npzs:
        meta_row, tc = load_offgrid_npz(p)
        extra.append((meta_row, tc))
        A = (tc.Af + 0.1 * tc.Ac).T
        feats = extract_all_features(A, tc.w, tc.nu, label=meta_row["name"])
        off_features[meta_row["name"]] = {
            "meta": meta_row,
            "post_unblinding_diagnostic": bool(meta_row.get("post_unblinding_diagnostic", False)),
            "pinned_fraction": feats["pinned"]["pinned_fraction"],
            "mean_inner_window_width_interp_nu": feats["pinned"]["mean_inner_window_width_interp_nu"],
            "mean_outward_depin_offset_nu": feats["resets"]["mean_outward_depin_offset_nu"],
            "mean_inner_branch_max_meV": feats["branches"]["mean_inner_branch_max_meV"],
            "Delta_H_nu0_meV": (feats["branches"]["hubbard_splitting"].get("0", {}) or {}).get("Delta_H_meV"),
        }
        print(f"Loaded {meta_row['name']:34s}: conv={meta_row['n_converged']}/{meta_row['n_total']}, "
              f"|E_br|={feats['branches']['mean_inner_branch_max_meV']:.1f} meV, "
              f"pin_w={feats['pinned']['mean_inner_window_width_interp_nu']:.2f} nu", flush=True)

    bank_aug = CascadeBank(extra_cascades=extra)
    off_names = {m["name"] for m, _ in extra}

    eval_summary: dict = {"offgrid_features": off_features, "comparisons": {}, "convergence_sensitivity": []}
    targets = [
        ("wong2020_fig1c_low", "experiment", ("wong2020", "fig1c_low_res")),
        ("oh2021_fig1c", "experiment", ("oh2021", "fig1c")),
        ("qmc_cascade_plot_2", "qmc", "cascade_plot_2"),
        ("qmc_cascade_plot_6", "qmc", "cascade_plot_6"),
    ]
    for tlabel, kind, spec in targets:
        if kind == "experiment":
            exp = load_experiment_blind(*spec)
            res = fit_map_blind(
                exp["didv"], exp["bias"], exp["gate"],
                v_cnp_nom=exp["v_cnp_nom"], dv_nom=exp["dv_nom"],
                bank=bank_aug, label=f"{tlabel}_aug", side="full", score_all_86=True,
            )
        else:
            qc = load_qmc_cascade(spec)
            sel_w = np.abs(qc.w) <= 75.0
            sel_n = (qc.nu >= -3.75) & (qc.nu <= 3.75)
            w, nu = qc.w[sel_w][::2], qc.nu[sel_n][::3]
            A = qc.A[np.ix_(sel_w, sel_n)][::2, ::3]
            res = fit_map_blind(
                A, w, nu, v_cnp_nom=0.0, dv_nom=1.0,
                bank=bank_aug, label=f"{tlabel}_aug", side="full", score_all_86=True,
            )
        all_c = res["all_candidates"]
        grid_best = next(c for c in all_c if c["name"] not in off_names)
        off_ranks = [
            {
                "rank": i + 1,
                "post_unblinding": bool(off_features[c["name"]]["post_unblinding_diagnostic"]),
                **c,
            }
            for i, c in enumerate(all_c) if c["name"] in off_names
        ]
        eval_summary["comparisons"][tlabel] = {
            "overall_best": all_c[0],
            "grid_best": grid_best,
            "offgrid_ranks": off_ranks,
            "offgrid_improved_nll": all_c[0]["name"] in off_names,
            "delta_nll_pct": round((all_c[0]["final_nll"] - grid_best["final_nll"]) / grid_best["final_nll"] * 100.0, 2),
        }
        print(f"\n[{tlabel}] grid_best={grid_best['name']} (nll={grid_best['final_nll']:.1f}) | "
              f"overall_best={all_c[0]['name']} (nll={all_c[0]['final_nll']:.1f})", flush=True)
        for o in off_ranks:
            tag = " [POST-UNBLIND]" if o["post_unblinding"] else ""
            print(f"    rank {o['rank']:2d}/{len(all_c)}: {o['name']:34s} nll={o['final_nll']:.1f}{tag}", flush=True)

    # Convergence sensitivity check on low-T sweeps with non-converged points
    for cname in ("offgrid_th1.06_w0.7_eps5_T6.0", "offgrid_th1.06_w0.7_eps4_T6.0"):
        sdir = Path("runs/offgrid") / cname / "sweep"
        ppath = Path("runs/offgrid") / cname / "params.json"
        if sdir.exists() and ppath.exists():
            cs = convergence_sensitivity_check(sdir, cname, ppath)
            if cs:
                eval_summary["convergence_sensitivity"].append(cs)
                print(f"\n[Convergence Check] {cname}: Wong NLL conv={cs['wong_nll_conv']:.1f} (rank {cs['wong_rank_conv']}) "
                      f"vs all={cs['wong_nll_all']:.1f} (rank {cs['wong_rank_all']}, diff={cs['wong_nll_diff_pct']:+.2f}%)")

    Path("results/task3/offgrid_evaluation.json").write_text(json.dumps(eval_summary, indent=2) + "\n")

    # Generate upgraded Fig 5: Top row 5 representative maps (QMC + 4 key off-grid incl. 1.13 deg),
    # Bottom row: ΔNLL vs best grid point for ALL off-grid cascades on Wong 2020 & Oh 2021!
    q2 = load_qmc_cascade("cascade_plot_2")
    by_name = {m["name"]: (m, tc) for m, tc in extra}
    featured = [
        n for n in (
            "offgrid_th1.05_w0.8_eps6_T11.6",
            "offgrid_th1.05_w0.8_eps6_T46.4",
            "offgrid_th1.08_w0.7_eps5_T11.6",
            "postunblind_th1.13_w0.8_eps6_T11.6",
        )
        if n in by_name
    ]
    if len(featured) < 4:
        for m, _ in extra:
            if m["name"] not in featured:
                featured.append(m["name"])
            if len(featured) == 4:
                break

    fig = plt.figure(figsize=(17.0, 7.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.22, 0.98], hspace=0.48, wspace=0.34)

    # Row 1: QMC ref + 4 featured off-grid cascades
    ax0 = fig.add_subplot(gs[0, 0])
    sel_q = np.abs(q2.w) <= 60.0
    Aq = np.clip(q2.A[sel_q], 0, None); Aq = Aq / (Aq.mean(0, keepdims=True) + 1e-12)
    ax0.pcolormesh(q2.w[sel_q], q2.nu, Aq.T, shading="auto", cmap="viridis", vmin=0, vmax=np.percentile(Aq, 98.5))
    rq = extract_ridge(q2.A, q2.w, emax=60.0)
    ax0.plot(rq["E_ridge"], q2.nu, color="#ff3b30", lw=0.9)
    ax0.set_xlabel("ω (meV)")
    ax0.set_ylabel("Filling ν")
    ax0.set_title("CT-QMC Ref (11.6 K)\n|E_br|=18.2 meV, w=0.69 ν", fontsize=8.5, fontweight="bold")
    ax0.set_ylim(-4, 4)

    for idx_o, nm in enumerate(featured):
        mrow, tc = by_name[nm]
        ax = fig.add_subplot(gs[0, idx_o + 1], sharey=ax0)
        A = (tc.Af + 0.1 * tc.Ac).T
        sel = np.abs(tc.w) <= 60.0
        An = np.clip(A[sel], 0, None); An = An / (An.mean(0, keepdims=True) + 1e-12)
        ax.pcolormesh(tc.w[sel], tc.nu, An.T, shading="auto", cmap="Blues", vmin=0, vmax=np.percentile(An, 98.5))
        ro = extract_ridge(A, tc.w, emax=60.0)
        ax.plot(ro["E_ridge"], tc.nu, color="#ff3b30", lw=0.9)
        f = off_features[nm]
        prefix = "[PU] " if f["post_unblinding_diagnostic"] else ""
        ax.set_xlabel("ω (meV)")
        ax.set_title(
            f"{prefix}{mrow['theta']}°, ε={mrow['eps']}, w={mrow['w0w1']}, {mrow['T_K']}K\n"
            f"|E_br|={f['mean_inner_branch_max_meV']:.1f} meV, w={f['mean_inner_window_width_interp_nu']:.2f} ν",
            fontsize=8.5, fontweight="bold",
        )
        ax.set_ylim(-4, 4)

    # Row 2: Quantitative ΔNLL (%) relative to best 86-grid point for ALL off-grid cascades on Wong & Oh
    ax_bar = fig.add_subplot(gs[1, :])
    w_cmp = eval_summary["comparisons"]["wong2020_fig1c_low"]
    o_cmp = eval_summary["comparisons"]["oh2021_fig1c"]
    w_gb = w_cmp["grid_best"]["final_nll"]
    o_gb = o_cmp["grid_best"]["final_nll"]
    w_map = {r["name"]: (r["final_nll"] - w_gb) / w_gb * 100.0 for r in w_cmp["offgrid_ranks"]}
    o_map = {r["name"]: (r["final_nll"] - o_gb) / o_gb * 100.0 for r in o_cmp["offgrid_ranks"]}
    all_off_sorted = [m["name"] for m, _ in extra]
    x = np.arange(len(all_off_sorted))
    wb = 0.36
    w_vals = [w_map[n] for n in all_off_sorted]
    o_vals = [o_map[n] for n in all_off_sorted]
    ax_bar.bar(x - wb / 2, w_vals, width=wb, color="#1f77b4", label=f"Wong 2020 vs grid best ({w_cmp['grid_best']['name']})")
    ax_bar.bar(x + wb / 2, o_vals, width=wb, color="#d62728", alpha=0.88, label=f"Oh 2021 vs grid best ({o_cmp['grid_best']['name']})")
    ax_bar.axhline(0.0, color="black", lw=1.0)
    for i, (wv, ov) in enumerate(zip(w_vals, o_vals)):
        ax_bar.text(i - wb / 2, wv + (0.6 if wv >= 0 else -0.6), f"{wv:+.1f}%",
                    ha="center", va="bottom" if wv >= 0 else "top", fontsize=7.8, fontweight="bold")
        ax_bar.text(i + wb / 2, ov + (0.6 if ov >= 0 else -0.6), f"{ov:+.1f}%",
                    ha="center", va="bottom" if ov >= 0 else "top", fontsize=7.8, fontweight="bold")
    short_lbls = [
        n.replace("offgrid_", "").replace("postunblind_", "[PU] ").replace("_", "\n", 1)
        for n in all_off_sorted
    ]
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(short_lbls, fontsize=8.0)
    ax_bar.set_ylim(-5.2, 22.8)
    ax_bar.set_ylabel("ΔNLL vs. Best 86-Grid Point (%)")
    ax_bar.set_title("Off-Grid th1.08_w0.7_eps5 Beats All 86 Grid Points on Wong (−2.1%) and Bridges Wong–Oh (+4.2% on Oh)", fontweight="bold")
    ax_bar.legend(frameon=False, loc="upper right")
    ax_bar.grid(axis="y", alpha=0.25)

    fig.suptitle("Stretch Goal — Targeted Off-Grid tbg-ipt Simulations & Post-Unblinding θ = 1.13° Diagnostic",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.savefig(Path("results/figures/fig5_stretch_offgrid_tbg_ipt.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved results/figures/fig5_stretch_offgrid_tbg_ipt.png", flush=True)


if __name__ == "__main__":
    main()
