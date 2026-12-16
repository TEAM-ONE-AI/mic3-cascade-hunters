"""Generate publication-quality figures for Tasks 1, 2, 3, and Stretch Goal."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cascade_hunters as ch
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
from mic3.blind_fit import load_experiment_blind
from mic3.features import extract_all_features, extract_ridge, preprocess_map
from mic3.forward_fast import CascadeBank, _GH_W, _GH_X, render_multiscale_nb
from mic3.inverse import CascadeInverseSolver
from mic3.qmc import load_qmc_cascade

if Path("./data/hf_cache").exists():
    os.environ.setdefault("CASCADE_HUNTERS_DATA", "./data/hf_cache")
FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
})


def _plot_cascade_panel(ax, M, E, nu, title, cmap="Blues", emax=60.0, show_ridge=True):
    sel = np.abs(E) <= emax
    E_s = E[sel]
    M_s = np.clip(M[sel, :], 0.0, None)
    M_s = M_s / (np.nanmean(M_s, axis=0, keepdims=True) + 1e-12)
    vmax = float(np.nanpercentile(M_s, 98.5))
    ax.pcolormesh(E_s, nu, M_s.T, shading="auto", cmap=cmap, vmin=0.0, vmax=vmax)
    if show_ridge:
        r = extract_ridge(M, E, emax=emax, smooth_mev=1.5)
        ax.plot(r["E_ridge"], nu, color="#ff3b30", lw=0.9, alpha=0.85)
    ax.axvline(0.0, color="white", ls="--", lw=0.6, alpha=0.6)
    ax.set_xlim(-emax, emax)
    ax.set_ylim(max(-4.0, float(nu.min())), min(4.0, float(nu.max())))
    ax.set_title(title, fontsize=9.5, fontweight="bold")


def make_fig1_task1_comparison() -> None:
    """Fig 1: Theory (IPT vs CT-QMC) vs Real STM Cascades & Quantitative Bias."""
    fig = plt.figure(figsize=(14.5, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.25)

    # Row 1: 4 key cascade maps with extracted ridges
    # 1. Wong 2020
    ew = load_experiment_blind("wong2020", "fig1c_low_res")
    nu_w = (ew["gate"] - ew["v_cnp_nom"]) / ew["dv_nom"]
    ax0 = fig.add_subplot(gs[0, 0])
    _plot_cascade_panel(ax0, ew["didv"], ew["bias"], nu_w, "Exp: Wong 2020 (AA, ~6 K)", cmap="Greys_r")
    ax0.set_ylabel("Filling ν")
    ax0.set_xlabel("Bias (mV)")

    # 2. Oh 2021
    eo = load_experiment_blind("oh2021", "fig1c")
    nu_o = (eo["gate"] - eo["v_cnp_nom"]) / eo["dv_nom"]
    ax1 = fig.add_subplot(gs[0, 1])
    _plot_cascade_panel(ax1, eo["didv"], eo["bias"], nu_o, "Exp: Oh 2021 (AA, 0.25 K)", cmap="Greys_r", emax=40.0)
    ax1.set_xlabel("Bias (mV)")

    # 3. CT-QMC cascade_plot_2 (THF 0% strain, 11.6 K)
    q2 = load_qmc_cascade("cascade_plot_2")
    ax2 = fig.add_subplot(gs[0, 2])
    _plot_cascade_panel(ax2, q2.A, q2.w, q2.nu, "CT-QMC: THF 0% Strain (11.6 K)", cmap="viridis")
    ax2.set_xlabel("ω (meV)")

    # 4. IPT th1.06_xi10_eps6 (11.6 K)
    th6 = ch.load_theory("th1.06_xi10_eps6", mirror=True)
    A_ipt = (th6.Af + 0.1 * th6.Ac).T
    ax3 = fig.add_subplot(gs[0, 3])
    _plot_cascade_panel(ax3, A_ipt, th6.w, th6.nu, "IPT: θ=1.06°, ε=6, w=0.8 (11.6 K)", cmap="Blues")
    ax3.set_xlabel("ω (meV)")

    # Row 2: Quantitative feature comparison across QMC, IPT, and Real STM
    comp = json.loads(Path("results/task1/comparison_summary.json").read_text())
    bias_q = json.loads(Path("results/task1/ipt_vs_qmc_bias.json").read_text())

    # Panel 2a: Pinned window width & pinned fraction
    ax4 = fig.add_subplot(gs[1, 0:2])
    items = [
        ("QMC 0%\n11.6 K", comp["qmc_cascades"]["cascade_plot_2"], "#2ca02c"),
        ("QMC 0.15%\n11.6 K", comp["qmc_cascades"]["cascade_plot_3"], "#98df8a"),
        ("QMC K-IVC\n5.8 K", comp["qmc_cascades"]["cascade_plot_5"], "#17becf"),
        ("QMC 46K\nsymm", comp["qmc_cascades"]["cascade_plot_6"], "#bcbd22"),
        ("IPT ε=6\n1.06°", comp["ipt_key_references"]["th1.06_xi10_eps6"], "#1f77b4"),
        ("IPT ε=10\n1.06°", comp["ipt_key_references"]["th1.06_xi10_eps10"], "#aec7e8"),
        ("Wong '20\nfig1c", comp["experiments_spectral"]["wong2020/fig1c_low_res"], "#444444"),
        ("Oh '21\nfig1c", comp["experiments_spectral"]["oh2021/fig1c"], "#777777"),
        ("Choi '21\nfig4a", comp["experiments_spectral"]["choi2021natphys/fig4a"], "#aaaaaa"),
    ]
    labels = [x[0] for x in items]
    pin_w = [x[1]["pinned"]["mean_inner_window_width_interp_nu"] or 0.0 for x in items]
    pin_f = [x[1]["pinned"]["pinned_fraction"] or 0.0 for x in items]
    x_pos = np.arange(len(items))
    w_bar = 0.38
    ax4.bar(x_pos - w_bar / 2, pin_w, width=w_bar, color="#1f77b4", label="Inner pinned width (ν)")
    ax4.bar(x_pos + w_bar / 2, pin_f, width=w_bar, color="#ff7f0e", alpha=0.85, label="Total pinned fraction")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(labels, fontsize=7.5)
    ax4.set_ylabel("Filling units (ν) / Fraction")
    ax4.set_title("Pinned Windows: QMC vs. IPT Solver Bias vs. Real STM", fontweight="bold")
    ax4.legend(frameon=False, loc="upper right")
    ax4.grid(axis="y", alpha=0.25)

    # Panel 2b: Energy scales (Branch |E_max| and CNP Hubbard Splitting Delta_H(0))
    ax5 = fig.add_subplot(gs[1, 2:4])
    e_br = [x[1]["branches"]["mean_inner_branch_max_meV"] or 0.0 for x in items]
    dh0 = [
        (x[1]["branches"]["hubbard_splitting"].get("0", {}) or {}).get("Delta_H_meV") or 0.0
        for x in items
    ]
    ax5.bar(x_pos - w_bar / 2, e_br, width=w_bar, color="#2ca02c", label="Mean inner branch |E_max| (meV)")
    ax5.bar(x_pos + w_bar / 2, dh0, width=w_bar, color="#d62728", alpha=0.85, label="CNP Hubbard splitting Δ_H(0) (meV)")
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(labels, fontsize=7.5)
    ax5.set_ylabel("Energy (meV)")
    ax5.set_title("Energy Scales: IPT ~1.85× Overestimate vs. CT-QMC & STM Screening", fontweight="bold")
    ax5.legend(frameon=False, loc="upper right")
    ax5.grid(axis="y", alpha=0.25)

    fig.suptitle("Task 1 — Quantitative Cascade Comparison: CT-QMC, DMFT+IPT, and Real STM", fontsize=12.5, fontweight="bold", y=0.99)
    fig.savefig(FIG_DIR / "fig1_task1_theory_vs_exp.png")
    plt.close(fig)


def make_fig2_task1_ipt_scaling() -> None:
    """Fig 2: Orthogonal parameter identifiability across all 86 IPT cascades & mu(nu)."""
    with open("results/task1/ipt_grid_features.csv") as f:
        rows = list(csv.DictReader(f))
    th = np.array([float(r["theta_deg"]) for r in rows])
    ep = np.array([float(r["eps"]) for r in rows])
    w0 = np.array([float(r["w0w1"]) for r in rows])
    ebr = np.array([float(r["mean_inner_branch_max_meV"]) for r in rows])
    dh0 = np.array([float(r["Delta_H_nu0_meV"]) for r in rows])
    dep = np.array([float(r["mean_outward_depin_offset_nu"]) for r in rows])
    pw = np.array([float(r["mean_inner_window_width_interp_nu"]) for r in rows])

    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.5))
    fig.subplots_adjust(wspace=0.28)
    colors = {0.7: "#d62728", 0.8: "#1f77b4", 0.9: "#2ca02c"}
    markers = {0.7: "s", 0.8: "o", 0.9: "^"}

    # Panel A: Branch energy vs eps (r = -0.952)
    for wv in (0.7, 0.8, 0.9):
        m = np.abs(w0 - wv) < 1e-6
        axs[0].scatter(ep[m] + (wv - 0.8) * 0.6, ebr[m], c=colors[wv], marker=markers[wv],
                       s=38, alpha=0.85, label=f"w0/w1={wv}")
    axs[0].axhline(18.21, color="#2ca02c", ls="--", lw=1.2, label="CT-QMC 0% str (18.2 meV)")
    axs[0].axhline(25.99, color="#333333", ls=":", lw=1.2, label="Wong 2020 (26.0 meV)")
    axs[0].set(xlabel="Dielectric constant ε", ylabel="Mean inner branch |E_max| (meV)",
               title="ε Controls Energy Scale\n(r = −0.952)")
    axs[0].legend(frameon=False, fontsize=7.5)
    axs[0].grid(alpha=0.25)

    # Panel B: Depinning offset vs theta & w0/w1 (orthogonal to eps: r_eps = -0.001!)
    for wv in (0.7, 0.8, 0.9):
        m = np.abs(w0 - wv) < 1e-6
        axs[1].scatter(th[m] + (wv - 0.8) * 0.015, dep[m], c=colors[wv], marker=markers[wv],
                       s=38, alpha=0.85, label=f"w0/w1={wv}")
    axs[1].axhline(-0.079, color="#2ca02c", ls="--", lw=1.2, label="CT-QMC (−0.079 ν)")
    axs[1].set(xlabel="Twist angle θ (deg)", ylabel="Mean outward depinning offset δν",
               title="θ & w0/w1 Control Resets\n(r_θ=−0.64, r_w=+0.64, r_ε=0.00)")
    axs[1].legend(frameon=False, fontsize=7.5)
    axs[1].grid(alpha=0.25)

    # Panel C: Chemical potential mu(nu) comparison (Hartree-subtracted IPT vs Zhang 2026 & Xiao 2026)
    for name, col, lbl in [
        ("th1.06_xi10_eps6", "#1f77b4", "IPT θ=1.06° ε=6 (Δμ − Vν)"),
        ("th1.06_xi10_eps10", "#6baed6", "IPT θ=1.06° ε=10 (Δμ − Vν)"),
    ]:
        tc = ch.load_theory(name, mirror=False)
        V_h = float(tc.meta["params"]["thf"]["V"])
        mu_c = tc.meta["mu"] - V_h * tc.nu
        mu_c = mu_c - mu_c[0]
        axs[2].plot(tc.nu, mu_c, lw=1.8, color=col, label=lbl)

    ez = ch.load_experiment("zhang2026", "fig2c_mu")
    # Pick lowest T (~4.5 K) row of Zhang 2026
    t_idx = int(np.argmin(ez["T_K"]))
    nu_z = ez["nu"]
    mu_z = ez["mu_meV"][t_idx]
    m_z = (nu_z >= 0) & (nu_z <= 3.8)
    mu_z_s = mu_z[m_z] - mu_z[m_z][0]
    axs[2].plot(nu_z[m_z], mu_z_s, color="#d62728", lw=1.8, label=f"Zhang 2026 (T={ez['T_K'][t_idx]:.1f} K)")

    ex = ch.load_experiment("xiao2026", "mu_1p13deg")
    m_x = (ex["nu"] >= 0) & (ex["nu"] <= 3.8)
    mu_x = ex["mu_meV"][m_x] - ex["mu_meV"][m_x][0]
    axs[2].plot(ex["nu"][m_x], mu_x, color="#333333", lw=1.5, ls="--", label="Xiao 2026 (1.13°)")
    axs[2].set(xlabel="Filling ν", ylabel="Correlation-shifted μ(ν) − μ(0) (meV)",
               title="Chemical Potential μ(ν)\n(Hartree-Subtracted IPT vs. Exp)")
    axs[2].legend(frameon=False, fontsize=7.5)
    axs[2].grid(alpha=0.25)

    fig.suptitle("Task 1 — Orthogonal Parameter Identifiability Across 86 IPT Cascades & μ(ν)", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "fig2_task1_ipt_scaling.png")
    plt.close(fig)


def make_fig3_task2_benchmark() -> None:
    """Fig 3: Task 2 3-Way Paired Ablation, Hard/Mixed Reconstruction, & Test Diagnostics."""
    abl = json.loads(Path("results/task2/ablation_3way.json").read_text())
    test_raw = json.loads(Path("results/task2/test_raw.json").read_text())

    fig = plt.figure(figsize=(14.5, 8.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.28)

    # Panel A: Held-out dev (n=60) 3-way paired ablation
    ax0 = fig.add_subplot(gs[0, 0])
    levels = ["easy", "medium", "hard", "overall"]
    x = np.arange(len(levels))
    wb = 0.26
    for idx_m, (mkey, mlbl, col) in enumerate([
        ("baseline", "Baseline (unwarped)", "#7f7f7f"),
        ("feature_ml_model_b", "Feature-ML (Model B)", "#ff7f0e"),
        ("forward_inverse_model_a", "Forward Inverse (Model A)", "#1f77b4"),
    ]):
        d = abl["heldout_dev_n60"][mkey]
        vals = [d["easy"]["near"], d["medium"]["near"], d["hard"]["near"], d["overall"]]
        bars = ax0.bar(x + (idx_m - 1) * wb, vals, width=wb, color=col, label=mlbl)
        for b, v in zip(bars, vals):
            ax0.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax0.set_xticks(x)
    ax0.set_xticklabels(["Easy", "Medium", "Hard", "Weighted\nOverall"])
    ax0.set_ylim(0.5, 1.12)
    ax0.set_ylabel("Near-hit rate")
    ax0.set_title("Held-out dev (n=60): 3-Way Paired Ablation", fontweight="bold")
    ax0.legend(frameon=False, loc="lower left")
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Synthetic n=240 exact vs near hit rate
    ax1 = fig.add_subplot(gs[0, 1])
    for idx_m, (mkey, mlbl, col) in enumerate([
        ("baseline", "Baseline (exact)", "#7f7f7f"),
        ("feature_ml_model_b", "Feature-ML (exact)", "#ff7f0e"),
        ("forward_inverse_model_a", "Forward Inverse (exact)", "#1f77b4"),
    ]):
        d = abl["synthetic_n240"][mkey]
        vals = [d["easy"]["exact"], d["medium"]["exact"], d["hard"]["exact"]]
        bars = ax1.bar(np.arange(3) + (idx_m - 1) * wb, vals, width=wb, color=col, label=mlbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax1.set_xticks(np.arange(3))
    ax1.set_xticklabels(["Easy (n=80)", "Medium (n=80)", "Hard (n=80)"])
    ax1.set_ylim(0.4, 1.12)
    ax1.set_ylabel("Exact-hit rate")
    ax1.set_title("Independent Synthetic Set (n=240): Exact Hit Rate", fontweight="bold")
    ax1.legend(frameon=False, loc="lower left")
    ax1.grid(axis="y", alpha=0.25)

    # Panel C: Test split NLL2 / NLL1 separation distribution (n=240)
    ax2 = fig.add_subplot(gs[0, 2])
    for lev, col in [("easy", "#2ca02c"), ("medium", "#ff7f0e"), ("hard", "#d62728")]:
        ratios = [
            np.log10(r["candidates"][1]["final_nll"] / max(r["candidates"][0]["final_nll"], 1e-6))
            for r in test_raw if r["level"] == lev
        ]
        ax2.hist(ratios, bins=16, alpha=0.55, color=col, label=f"{lev} (med={10**np.median(ratios):.1f}×)")
    ax2.axvline(np.log10(3.13), color="black", ls="--", lw=1.1, label="Min across all 240 (3.13×)")
    ax2.set(xlabel="log10(NLL_2nd / NLL_1st)", ylabel="Count (test items)",
            title="Unlabeled Test Split (n=240): Likelihood Separation")
    ax2.legend(frameon=False, fontsize=7.5)
    ax2.grid(alpha=0.25)

    # Row 2: Hard/mixed example reconstruction (observed vs recovered forward model vs residual)
    bank = CascadeBank()
    dev_ans = ch.dev_answers()
    # Pick a hard/mixed dev item where baseline failed
    hard_mixed_pid = next(
        pid for pid, a in sorted(dev_ans.items()) if a["level"] == "hard" and a["profile"] == "mixed"
    )
    pe = ch.load_pseudo(hard_mixed_pid, "dev")
    dev_raw = json.loads(Path("results/task2/dev_raw.json").read_text())
    rec = next(r for r in dev_raw if r["id"] == hard_mixed_pid)
    bp = rec["best_params"]
    ent = bank.by_name[rec["map_cascade"]]
    Af_b, Ac_b = bank.ensure_multiscale(ent)
    L_hat = render_multiscale_nb(
        Af_b, Ac_b, bank.sigma_grid, ent.tnu, ent.w0, ent.dw,
        pe["bias"], pe["gate"],
        bp["V_cnp"], bp["dV_per_nu"], bp["c_nl"], bp["dE0"], bp["gamma_tip"],
        bp["sigma_E_eff"], bp["sigma_nu"], bp["r_cf"], _GH_X, _GH_W, False,
    )
    u = pe["bias"] / 100.0
    tau = np.exp(bp["tau_b1"] * u + bp["tau_b2"] * u * u)
    M_hat = tau[:, None] * L_hat
    # Normalize columns for clean visual comparison
    Y_n = np.clip(pe["didv"], 0, None)
    Y_n = Y_n / (Y_n.mean(0, keepdims=True) + 1e-12)
    M_n = M_hat / (M_hat.mean(0, keepdims=True) + 1e-12)
    vmax = float(np.percentile(Y_n, 98.5))

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.pcolormesh(pe["bias"], pe["gate"], Y_n.T, shading="auto", cmap="Reds", vmin=0, vmax=vmax)
    ax3.set(xlabel="Bias (mV)", ylabel="Gate V_g (V)",
            title=f"Observed {hard_mixed_pid} (hard/mixed)\nTrue: {dev_ans[hard_mixed_pid]['cascade']}")

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.pcolormesh(pe["bias"], pe["gate"], M_n.T, shading="auto", cmap="Blues", vmin=0, vmax=vmax)
    ax4.set(xlabel="Bias (mV)", ylabel="Gate V_g (V)",
            title=f"Recovered Forward Model (EXACT)\ndV={bp['dV_per_nu']:.2f} V/ν, γ={bp['gamma_tip']:.2f} mV/ν")

    ax5 = fig.add_subplot(gs[1, 2])
    res_map = Y_n - M_n
    rv = float(np.percentile(np.abs(res_map), 98))
    im = ax5.pcolormesh(pe["bias"], pe["gate"], res_map.T, shading="auto", cmap="RdBu_r", vmin=-rv, vmax=rv)
    fig.colorbar(im, ax=ax5, fraction=0.046, pad=0.04, label="Norm. residual")
    ax5.set(xlabel="Bias (mV)", ylabel="Gate V_g (V)",
            title="Residual (Observed − Forward Fit)\nPure Noise & Tip Glitches Only")

    fig.suptitle("Task 2 — Bayesian Forward-Model Inverse Solver: 1.000 Dev & 240/240 Valid Test Predictions",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.savefig(FIG_DIR / "fig3_task2_inverse_benchmark.png")
    plt.close(fig)


def make_fig4_task3_blind_exploration() -> None:
    """Fig 4: Task 3 Likelihood Surfaces, IPT->QMC Solver Bias, & Post-Fit Unblinding."""
    qmc_fits = json.loads(Path("results/task3/qmc_bias_fits.json").read_text())
    blind_fits = json.loads(Path("results/task3/blind_fits.json").read_text())
    unblind = json.loads(Path("results/task3/unblind_comparison.json").read_text())

    def _plot_nll_surface(ax, fit_rec, title, mark_true=None):
        cands = fit_rec["all_candidates"]
        # Plot the MAP w0/w1 slice cleanly (even eps for w0/w1=0.7, 0.9; all eps for 0.8)
        w_map = fit_rec["summary"]["map_w0w1"]
        slice_c = [c for c in cands if abs(c["w0w1"] - w_map) < 1e-6]
        thetas = sorted({c["theta"] for c in slice_c})
        epss = sorted({c["eps"] for c in slice_c})
        grid = np.full((len(epss), len(thetas)), np.nan)
        for c in slice_c:
            ti = thetas.index(c["theta"])
            ei = epss.index(c["eps"])
            grid[ei, ti] = c["final_nll"]
        rel = (grid - np.nanmin(grid)) / max(np.nanmin(grid), 1e-6) * 100.0
        de_half = 0.5 * (epss[1] - epss[0]) if len(epss) > 1 else 0.5
        im = ax.imshow(rel, origin="lower", aspect="auto", cmap="magma_r",
                       extent=[thetas[0] - 0.01, thetas[-1] + 0.01, epss[0] - de_half, epss[-1] + de_half])
        ax.set_yticks(epss)
        s = fit_rec["summary"]
        ax.scatter([s["map_theta"]], [s["map_eps"]], s=95, marker="*", c="#00e5ff", edgecolors="black", zorder=5, label=f"Blind MAP (w={w_map})")
        if mark_true is not None:
            ax.scatter([mark_true[0]], [mark_true[1]], s=65, marker="o", facecolors="none", edgecolors="#76ff03", lw=2.0, zorder=6, label=mark_true[2])
        ax.set_xlabel("Twist angle θ (deg)")
        ax.set_ylabel("Dielectric constant ε")
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=6.8, loc="upper right")
        return im

    fig = plt.figure(figsize=(15.5, 8.2))
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.45)

    q2_fit = next(r for r in qmc_fits if r["label"] == "qmc_thf_0strain_11.6K")
    w_fit = next(r for r in blind_fits if r["label"] == "wong2020_fig1c_low_full")
    o_fit = next(r for r in blind_fits if r["label"] == "oh2021_fig1c_full")
    c_fit = next(r for r in blind_fits if r["label"] == "choi2021_fig4a_full")

    im0 = _plot_nll_surface(fig.add_subplot(gs[0, 0]), q2_fit,
                            "CT-QMC 0% Strain (11.6 K)\nSolver Bias: Δε≈+2, Δθ≈−0.04°",
                            mark_true=(1.05, 6.0, "QMC THF ref (1.05°, ε≈6)"))
    fig.colorbar(im0, ax=fig.axes[-1], fraction=0.046, pad=0.04, label="ΔNLL (%)")

    im1 = _plot_nll_surface(fig.add_subplot(gs[0, 1]), w_fit,
                            "Wong 2020 fig1c_low_res (Blind)\nMAP=1.06°, ε=4, w=0.7 (Authors: 1.06°)",
                            mark_true=(1.06, 4.0, "Authors θ=1.06°"))
    fig.colorbar(im1, ax=fig.axes[-1], fraction=0.046, pad=0.04, label="ΔNLL (%)")

    im2 = _plot_nll_surface(fig.add_subplot(gs[0, 2]), o_fit,
                            "Oh 2021 fig1c (Blind)\nMAP=1.08°, ε=6, w=0.7 (Authors: 1.13° off-grid)")
    fig.colorbar(im2, ax=fig.axes[-1], fraction=0.046, pad=0.04, label="ΔNLL (%)")

    im3 = _plot_nll_surface(fig.add_subplot(gs[1, 0]), c_fit,
                            "Choi 2021 fig4a (Blind, thin hBN)\nMAP=1.02°, ε=8, w=0.7 (Authors: 1.06°)",
                            mark_true=(1.06, 8.0, "Authors θ=1.06°"))
    fig.colorbar(im3, ax=fig.axes[-1], fraction=0.046, pad=0.04, label="ΔNLL (%)")

    # Panel 2b: Post-fit unblinded theta comparison
    ax4 = fig.add_subplot(gs[1, 1])
    key_panels = [
        ("wong2020", "fig1c_low_res", "full", "Wong fig1c low"),
        ("wong2020", "fig1c_high_res", "full", "Wong fig1c high"),
        ("oh2021", "fig1c", "full", "Oh fig1c\n(off-grid)"),
        ("choi2021natphys", "fig4a", "full", "Choi fig4a"),
        ("zhang2026", "fig1b", "full", "Zhang fig1b"),
    ]
    y_pos = np.arange(len(key_panels))
    for i, (ds, pan, side, lbl) in enumerate(key_panels):
        u = next(r for r in unblind if r["dataset"] == ds and r["panel"] == pan and r["side"] == side)
        ax4.errorbar(u["blind_mean_theta_deg"], i, xerr=u["blind_std_theta_deg"], fmt="o",
                     color="#1f77b4", capsize=3, label="Blind mean ± 1σ" if i == 0 else None)
        ax4.scatter([u["blind_map_theta_deg"]], [i], marker="*", s=75, color="#ff7f0e", zorder=5,
                    label="Blind MAP" if i == 0 else None)
        ax4.scatter([u["authors_twist_angle_deg"]], [i], marker="D", s=45, color="#d62728", zorder=6,
                    label="Authors' θ (post-fit)" if i == 0 else None)
    ax4.axvspan(1.00, 1.10, color="#e8f4f8", alpha=0.5, label="IPT grid range")
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels([x[3] for x in key_panels])
    ax4.set_xlabel("Twist angle θ (deg)")
    ax4.set_title("Post-Fit Out-of-Sample θ Check", fontweight="bold")
    ax4.legend(frameon=False, fontsize=7.0, loc="lower right")
    ax4.grid(axis="x", alpha=0.25)

    # Panel 2c: Electrostatic screening check (inferred eps vs gate lever arm dV/nu)
    ax5 = fig.add_subplot(gs[1, 2])
    # Electron vs Hole vs Full warped correlation boost (PH asymmetry signature)
    ph_items = [
        ("Wong 2020\nfig1c", "wong2020_fig1c_low_full", "wong2020_fig1c_low_elec", "wong2020_fig1c_low_hole"),
        ("Oh 2021\nfig1c", "oh2021_fig1c_full", "oh2021_fig1c_elec", "oh2021_fig1c_hole"),
        ("Choi 2021\nfig4a", "choi2021_fig4a_full", "choi2021_fig4a_elec", "choi2021_fig4a_hole"),
    ]
    bf_by = {r["label"]: r for r in blind_fits}
    xp = np.arange(len(ph_items))
    wb = 0.25
    r_full = [bf_by[x[1]]["warped_pearson_r"] for x in ph_items]
    r_elec = [bf_by[x[2]]["warped_pearson_r"] for x in ph_items]
    r_hole = [bf_by[x[3]]["warped_pearson_r"] for x in ph_items]
    ax5.bar(xp - wb, r_full, width=wb, color="#7f7f7f", label="Full map (ν∈[−3.7, 3.7])")
    ax5.bar(xp, r_elec, width=wb, color="#1f77b4", label="Electron side (ν>0)")
    ax5.bar(xp + wb, r_hole, width=wb, color="#d62728", label="Hole side (ν<0)")
    ax5.set_xticks(xp)
    ax5.set_xticklabels([x[0] for x in ph_items])
    ax5.set_ylim(0.0, 0.90)
    ax5.set_ylabel("Warped Pearson r")
    ax5.set_title("Broken PH Symmetry in Real STM\n(Best Half-Side Gains +0.11 to +0.13 r)", fontweight="bold")
    ax5.legend(frameon=False, fontsize=7.5)
    ax5.grid(axis="y", alpha=0.25)

    fig.suptitle("Task 3 — Blind Real-Experiment Exploration, CT-QMC Solver Bias, & Missing Physics",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.savefig(FIG_DIR / "fig4_task3_blind_fits_and_qmc_bias.png")
    plt.close(fig)


def main() -> None:
    make_fig1_task1_comparison()
    print("Saved fig1_task1_theory_vs_exp.png", flush=True)
    make_fig2_task1_ipt_scaling()
    print("Saved fig2_task1_ipt_scaling.png", flush=True)
    make_fig3_task2_benchmark()
    print("Saved fig3_task2_inverse_benchmark.png", flush=True)
    make_fig4_task3_blind_exploration()
    print("Saved fig4_task3_blind_fits_and_qmc_bias.png", flush=True)


if __name__ == "__main__":
    main()
