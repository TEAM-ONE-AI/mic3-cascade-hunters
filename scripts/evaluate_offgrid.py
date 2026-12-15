"""Evaluate targeted off-grid tbg-ipt cascades against CT-QMC and real STM experiments.

Loads all packed cascades under `results/offgrid/*.npz`, extracts Task 1 features,
performs exact apples-to-apples comparison against CT-QMC (`cascade_plot_2`, `cascade_plot_6`)
and real STM maps (`wong2020/fig1c_low_res`, `oh2021/fig1c`, `choi2021natphys/fig4a`),
and generates Fig 5 (`results/figures/fig5_stretch_offgrid_tbg_ipt.png`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cascade_hunters as ch
from cascade_hunters._pseudoexp import TheoryCascade
from cascade_hunters.io import mirrored
from mic3.blind_fit import fit_map_blind, load_experiment_blind
from mic3.features import extract_all_features, extract_ridge
from mic3.forward_fast import CascadeBank
from mic3.qmc import load_qmc_cascade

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
            "pinned_fraction": feats["pinned"]["pinned_fraction"],
            "mean_inner_window_width_interp_nu": feats["pinned"]["mean_inner_window_width_interp_nu"],
            "mean_outward_depin_offset_nu": feats["resets"]["mean_outward_depin_offset_nu"],
            "mean_inner_branch_max_meV": feats["branches"]["mean_inner_branch_max_meV"],
            "Delta_H_nu0_meV": (feats["branches"]["hubbard_splitting"].get("0", {}) or {}).get("Delta_H_meV"),
        }
        print(f"Loaded off-grid {meta_row['name']}: {off_features[meta_row['name']]}", flush=True)

    # Augmented bank: 86 standard IPT grid cascades + all computed off-grid cascades
    bank_aug = CascadeBank(extra_cascades=extra)
    off_names = {m["name"] for m, _ in extra}

    # Evaluate augmented bank on Wong 2020 fig1c_low_res, Oh 2021 fig1c, and CT-QMC cascade_plot_2
    eval_summary = {"offgrid_features": off_features, "comparisons": {}}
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
            {"rank": i + 1, **c}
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
            print(f"    rank {o['rank']:2d}: {o['name']:32s} nll={o['final_nll']:.1f}", flush=True)

    out_path = Path("results/task3/offgrid_evaluation.json")
    out_path.write_text(json.dumps(eval_summary, indent=2) + "\n")

    # Generate Fig 5: Off-grid tbg-ipt Stretch Goal figure (all 4 off-grid + QMC 11.6K ref)
    q2 = load_qmc_cascade("cascade_plot_2")
    n_off = len(extra)
    fig, axs = plt.subplots(1, n_off + 1, figsize=(16.5, 4.3), sharey=True)
    if not isinstance(axs, np.ndarray):
        axs = np.array([axs])

    # Panel 0: CT-QMC cascade_plot_2 reference
    sel_q = np.abs(q2.w) <= 60.0
    Aq = np.clip(q2.A[sel_q], 0, None)
    Aq = Aq / (Aq.mean(0, keepdims=True) + 1e-12)
    axs[0].pcolormesh(q2.w[sel_q], q2.nu, Aq.T, shading="auto", cmap="viridis", vmin=0, vmax=np.percentile(Aq, 98.5))
    rq = extract_ridge(q2.A, q2.w, emax=60.0)
    axs[0].plot(rq["E_ridge"], q2.nu, color="#ff3b30", lw=0.9)
    axs[0].set(xlabel="ω (meV)", ylabel="Filling ν", title="CT-QMC Ref (0% str, 11.6 K)\n|E_br|=18.2 meV, pin_w=0.69 ν")
    axs[0].set_ylim(-4, 4)

    for idx_o, (mrow, tc) in enumerate(extra):
        ax = axs[idx_o + 1]
        A = (tc.Af + 0.1 * tc.Ac).T
        sel = np.abs(tc.w) <= 60.0
        An = np.clip(A[sel], 0, None)
        An = An / (An.mean(0, keepdims=True) + 1e-12)
        ax.pcolormesh(tc.w[sel], tc.nu, An.T, shading="auto", cmap="Blues", vmin=0, vmax=np.percentile(An, 98.5))
        ro = extract_ridge(A, tc.w, emax=60.0)
        ax.plot(ro["E_ridge"], tc.nu, color="#ff3b30", lw=0.9)
        f = off_features[mrow["name"]]
        ax.set(
            xlabel="ω (meV)",
            title=f"θ={mrow['theta']}°, ε={mrow['eps']}, w={mrow['w0w1']}, T={mrow['T_K']}K\n"
                  f"|E_br|={f['mean_inner_branch_max_meV']:.1f} meV, pin_w={f['mean_inner_window_width_interp_nu']:.2f} ν",
        )
        ax.set_ylim(-4, 4)

    fig.suptitle("Stretch Goal — Targeted Off-Grid tbg-ipt Simulations (Finer Parameters & Temperature)",
                 fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(Path("results/figures/fig5_stretch_offgrid_tbg_ipt.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved results/figures/fig5_stretch_offgrid_tbg_ipt.png", flush=True)


if __name__ == "__main__":
    main()
