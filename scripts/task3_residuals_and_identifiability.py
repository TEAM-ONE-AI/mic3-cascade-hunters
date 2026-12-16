"""Task 3 Residual Diagnostics (Y vs Y_hat vs Y - Y_hat) & Full Parameter Identifiability.

Produces:
1. `results/task3/residual_diagnostics.json`: Exact orthogonal PH-symmetric vs PH-antisymmetric
   variance split, bias-band localization (|V|<=6 mV, 6-30 mV, >30 mV), integer-reset vs
   fractional-sector concentration, and signed bias/filling residual means for Wong 2020,
   Oh 2021, Choi 2021, and CT-QMC cascade_plot_2.
2. `results/task3/identifiability_analysis.json`: 1D profile-likelihood curves in theta, eps,
   and w0/w1 plus 5%/10% ΔNLL credible-set widths across all 86 cascades.
3. `results/figures/fig6_task3_experimental_residuals.png`: Aligned (Y, Y_hat, Y - Y_hat)
   heatmaps + residual decomposition bars.
4. `results/figures/fig7_task3_identifiability_landscapes.png`: Full 3-slice (w0/w1 = 0.7, 0.8, 0.9)
   ΔNLL landscapes and 1D profile-likelihood curves for Wong 2020, Oh 2021, Choi 2021, and CT-QMC.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mic3.blind_fit import load_experiment_blind
from mic3.forward_fast import CascadeBank, _GH_W, _GH_X, render_multiscale_nb
from mic3.qmc import load_qmc_cascade

if Path("./data/hf_cache").exists():
    os.environ.setdefault("CASCADE_HUNTERS_DATA", "./data/hf_cache")
FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
})


def reconstruct_fit_and_residual(
    fit_rec: dict[str, Any],
    bank: CascadeBank,
    didv: np.ndarray,
    bias: np.ndarray,
    gate: np.ndarray,
    v_cnp_nom: float,
    dv_nom: float,
) -> dict[str, Any]:
    """Reconstruct column-normalized observed Y, best warped IPT fit Y_hat, and residual R = Y - Y_hat."""
    ent = bank.by_name[fit_rec["map_cascade"]]
    Af_b, Ac_b = bank.ensure_multiscale(ent)
    bp = fit_rec["best_params"]
    L = render_multiscale_nb(
        Af_b, Ac_b, bank.sigma_grid, ent.tnu, ent.w0, ent.dw,
        bias, gate,
        bp["V_cnp"], bp["dV_per_nu"], bp["c_nl"], bp["dE0"], bp["gamma_tip"],
        bp["sigma_E_eff"], bp["sigma_nu"], bp["r_cf"], _GH_X, _GH_W, True,
    )
    u = bias / 100.0
    tau = np.exp(bp["tau_b1"] * u + bp["tau_b2"] * u * u)
    pred = tau[:, None] * L

    Yp = np.clip(didv, 0.0, None)
    Pp = np.clip(pred, 0.0, None)
    Yn = Yp / (Yp.mean(axis=0, keepdims=True) + 1e-12)
    Pn = Pp / (Pp.mean(axis=0, keepdims=True) + 1e-12)
    R = Yn - Pn
    nu = (gate - v_cnp_nom) / dv_nom

    # Exact Pearson r check
    yc = (Yn - Yn.mean()).ravel()
    pc = (Pn - Pn.mean()).ravel()
    pr = float(yc @ pc / (np.linalg.norm(yc) * np.linalg.norm(pc) + 1e-12))

    # 1. Orthogonal PH-symmetric vs PH-antisymmetric residual variance decomposition
    # Interpolate R onto a symmetric (E_sym, nu_sym) grid so R(-E, -nu) is exact
    e_lim = min(abs(float(bias[0])), abs(float(bias[-1])))
    nu_lim = min(abs(float(nu[0])), abs(float(nu[-1])))
    e_sym = np.linspace(-e_lim, e_lim, 121)
    nu_sym = np.linspace(-nu_lim, nu_lim, 81)
    R_tmp = np.array([np.interp(e_sym, bias, R[:, j]) for j in range(R.shape[1])]).T
    R_grid = np.array([np.interp(nu_sym, nu, R_tmp[i, :]) for i in range(len(e_sym))])
    R_flip = R_grid[::-1, ::-1]
    R_sym = 0.5 * (R_grid + R_flip)
    R_anti = 0.5 * (R_grid - R_flip)
    tot_sym_e = float(np.sum(R_grid ** 2)) + 1e-12
    ph_anti_frac = float(np.sum(R_anti ** 2) / tot_sym_e)
    ph_sym_frac = float(np.sum(R_sym ** 2) / tot_sym_e)

    # 2. Bias-energy region variance fractions & RMS (density-normalized: mean R^2 per region vs global)
    r2 = R ** 2
    mean_r2_all = float(np.mean(r2)) + 1e-12
    abs_e = np.abs(bias)
    m_zero = abs_e <= 6.0
    m_mid = (abs_e > 6.0) & (abs_e <= 30.0)
    m_high = abs_e > 30.0

    # 3. Reset-zone vs fractional mid-sector variance ratio
    dist_int = np.abs(nu - np.round(nu))
    m_reset = dist_int <= 0.25
    m_frac = dist_int > 0.25

    # 4. Signed bias & filling residual means
    m_pos_v = bias > 0.0
    m_neg_v = bias < 0.0
    m_elec = nu > 0.0
    m_hole = nu < 0.0

    # Mean residual near E_F (|V|<=4 mV): negative means experiment has LESS spectral weight at E_F
    # than symmetric IPT (i.e., suppressed zero-bias pinning / pseudogap!)
    m_ef = abs_e <= 4.0
    mean_r_ef = float(np.mean(R[m_ef, :])) if np.any(m_ef) else 0.0

    stats = {
        "map_cascade": fit_rec["map_cascade"],
        "warped_pearson_r": round(pr, 4),
        "rmse_norm": round(float(np.sqrt(mean_r2_all)), 4),
        "ph_antisymmetric_var_frac": round(ph_anti_frac, 4),
        "ph_symmetric_var_frac": round(ph_sym_frac, 4),
        "mean_residual_at_EF_abs4mV": round(mean_r_ef, 4),
        "rel_mse_zero_bias_le6mV": round(float(np.mean(r2[m_zero, :]) / mean_r2_all), 3) if np.any(m_zero) else None,
        "rel_mse_mid_bias_6_30mV": round(float(np.mean(r2[m_mid, :]) / mean_r2_all), 3) if np.any(m_mid) else None,
        "rel_mse_high_bias_gt30mV": round(float(np.mean(r2[m_high, :]) / mean_r2_all), 3) if np.any(m_high) else None,
        "var_frac_zero_bias_le6mV": round(float(np.sum(r2[m_zero, :]) / np.sum(r2)), 4) if np.any(m_zero) else None,
        "var_frac_mid_bias_6_30mV": round(float(np.sum(r2[m_mid, :]) / np.sum(r2)), 4) if np.any(m_mid) else None,
        "var_frac_high_bias_gt30mV": round(float(np.sum(r2[m_high, :]) / np.sum(r2)), 4) if np.any(m_high) else None,
        "rel_mse_integer_reset_zone": round(float(np.mean(r2[:, m_reset]) / mean_r2_all), 3) if np.any(m_reset) else None,
        "rel_mse_fractional_midsector": round(float(np.mean(r2[:, m_frac]) / mean_r2_all), 3) if np.any(m_frac) else None,
        "rel_mse_pos_bias": round(float(np.mean(r2[m_pos_v, :]) / mean_r2_all), 3),
        "rel_mse_neg_bias": round(float(np.mean(r2[m_neg_v, :]) / mean_r2_all), 3),
        "rel_mse_electron_side": round(float(np.mean(r2[:, m_elec]) / mean_r2_all), 3),
        "rel_mse_hole_side": round(float(np.mean(r2[:, m_hole]) / mean_r2_all), 3),
    }
    return {"Yn": Yn, "Pn": Pn, "R": R, "bias": bias, "nu": nu, "stats": stats}


def compute_identifiability(fit_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute 1D profile-likelihood curves and 5% / 10% ΔNLL credible-set widths."""
    cands = fit_rec["all_candidates"]
    min_nll = min(c["final_nll"] for c in cands)

    def _profile_1d(key: str) -> dict[str, Any]:
        vals = sorted({c[key] for c in cands})
        prof = {}
        for v in vals:
            best_v = min(c["final_nll"] for c in cands if abs(c[key] - v) < 1e-6)
            prof[str(v)] = round((best_v - min_nll) / min_nll * 100.0, 2)
        in_5 = [v for v in vals if prof[str(v)] <= 5.0]
        in_10 = [v for v in vals if prof[str(v)] <= 10.0]
        return {
            "delta_nll_pct": prof,
            "within_5pct_values": in_5,
            "within_10pct_values": in_10,
            "width_5pct": round(max(in_5) - min(in_5), 4) if in_5 else 0.0,
            "width_10pct": round(max(in_10) - min(in_10), 4) if in_10 else 0.0,
        }

    # Count how many of 86 candidates lie within 5% and 10% of minimum NLL
    n_in_5 = sum(1 for c in cands if (c["final_nll"] - min_nll) / min_nll * 100.0 <= 5.0)
    n_in_10 = sum(1 for c in cands if (c["final_nll"] - min_nll) / min_nll * 100.0 <= 10.0)
    return {
        "map_cascade": fit_rec["map_cascade"],
        "min_nll": round(min_nll, 2),
        "n_candidates_within_5pct": n_in_5,
        "n_candidates_within_10pct": n_in_10,
        "theta_profile": _profile_1d("theta"),
        "eps_profile": _profile_1d("eps"),
        "w0w1_profile": _profile_1d("w0w1"),
    }


def make_fig6_residuals(panels: list[tuple[str, dict[str, Any]]]) -> None:
    """Fig 6: Aligned Observed (Y), Best Warped Fit (Y_hat), Residual (Y - Y_hat) + Variance Breakdown."""
    fig = plt.figure(figsize=(16.5, 11.4))
    gs = fig.add_gridspec(len(panels), 4, width_ratios=[1.0, 1.0, 1.10, 1.15], hspace=0.40, wspace=0.42)

    for row_i, (title, rec) in enumerate(panels):
        Yn, Pn, R, bias, nu = rec["Yn"], rec["Pn"], rec["R"], rec["bias"], rec["nu"]
        st = rec["stats"]
        vmax = float(np.percentile(Yn, 98.5))
        rv = float(np.percentile(np.abs(R), 98.5))

        ax0 = fig.add_subplot(gs[row_i, 0])
        ax0.pcolormesh(bias, nu, Yn.T, shading="auto", cmap="Greys_r" if "QMC" not in title else "viridis", vmin=0, vmax=vmax)
        ax0.axvline(0.0, color="#00e5ff", ls="--", lw=0.6, alpha=0.6)
        ax0.set_ylabel(f"{title}\nFilling ν", fontweight="bold")
        if row_i == 0:
            ax0.set_title("Observed Y (col-norm)", fontweight="bold")
        if row_i == len(panels) - 1:
            ax0.set_xlabel("Bias / ω (meV)")

        ax1 = fig.add_subplot(gs[row_i, 1])
        ax1.pcolormesh(bias, nu, Pn.T, shading="auto", cmap="Blues", vmin=0, vmax=vmax)
        ax1.axvline(0.0, color="#ff3b30", ls="--", lw=0.6, alpha=0.6)
        ax1.set_title(f"Best Warped IPT: {st['map_cascade']}\n(r = {st['warped_pearson_r']:.3f})" if row_i > 0
                      else f"Best Warped IPT: {st['map_cascade']} (r={st['warped_pearson_r']:.3f})", fontsize=8.8)
        if row_i == len(panels) - 1:
            ax1.set_xlabel("Bias / ω (meV)")

        ax2 = fig.add_subplot(gs[row_i, 2])
        im = ax2.pcolormesh(bias, nu, R.T, shading="auto", cmap="RdBu_r", vmin=-rv, vmax=rv)
        ax2.axvline(0.0, color="black", ls="--", lw=0.6, alpha=0.6)
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
        ax2.set_title(f"Residual Y − Ŷ (RMSE={st['rmse_norm']:.2f})\nEF mean={st['mean_residual_at_EF_abs4mV']:+.2f}", fontsize=8.8)
        if row_i == len(panels) - 1:
            ax2.set_xlabel("Bias / ω (meV)")

        # Panel 4: Relative MSE concentration across physical regions + PH-antisymmetric fraction
        ax3 = fig.add_subplot(gs[row_i, 3])
        bars_x = np.arange(5)
        vals = [
            st["rel_mse_zero_bias_le6mV"] or 0.0,
            st["rel_mse_mid_bias_6_30mV"] or 0.0,
            st["rel_mse_high_bias_gt30mV"] or 0.0,
            st["rel_mse_integer_reset_zone"] or 0.0,
            st["ph_antisymmetric_var_frac"] * 2.0,  # scaled so 0.5 -> 1.0 parity line
        ]
        cols = ["#d62728", "#ff7f0e", "#9467bd", "#1f77b4", "#2ca02c"]
        ax3.bar(bars_x, vals, color=cols, alpha=0.88)
        ax3.axhline(1.0, color="black", ls=":", lw=0.9, label="Uniform parity (1.0)")
        for bx, bv, raw_lbl in zip(
            bars_x, vals,
            [
                f"{vals[0]:.2f}×", f"{vals[1]:.2f}×", f"{vals[2]:.2f}×",
                f"{vals[3]:.2f}×", f"{st['ph_antisymmetric_var_frac']*100:.0f}%",
            ],
        ):
            ax3.text(bx, bv + 0.05, raw_lbl, ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax3.set_xticks(bars_x)
        ax3.set_xticklabels(["|V|≤6\nmV", "6–30\nmV", ">30\nmV", "Reset\nzone", "PH-anti\n(×2)"], fontsize=7.3)
        ax3.set_ylim(0.0, max(2.2, max(vals) * 1.18))
        ax3.set_ylabel("Rel. MSE / (2×frac)")
        if row_i == 0:
            ax3.set_title("Residual Localization & PH Asymmetry", fontweight="bold")
        ax3.grid(axis="y", alpha=0.25)

    fig.suptitle("Task 3 — Real-Experiment Residual Diagnostics: Where Symmetric IPT Fails Against Nature",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.savefig(FIG_DIR / "fig6_task3_experimental_residuals.png")
    plt.close(fig)


def make_fig7_identifiability(
    wong_rec: dict[str, Any],
    oh_rec: dict[str, Any],
    choi_rec: dict[str, Any],
    qmc_rec: dict[str, Any],
    ident: dict[str, Any],
) -> None:
    """Fig 7: Full 3-slice (w0/w1=0.7, 0.8, 0.9) ΔNLL maps for Wong & Oh + 1D profile-likelihood valleys."""
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.95], hspace=0.45, wspace=0.35)

    def _plot_slice(ax, rec, wv, row_label, vmin_pct=0.0, vmax_pct=35.0):
        cands = rec["all_candidates"]
        min_all = min(c["final_nll"] for c in cands)
        sl = [c for c in cands if abs(c["w0w1"] - wv) < 1e-6]
        thetas = sorted({c["theta"] for c in sl})
        epss = sorted({c["eps"] for c in sl})
        grid = np.full((len(epss), len(thetas)), np.nan)
        for c in sl:
            grid[epss.index(c["eps"]), thetas.index(c["theta"])] = (c["final_nll"] - min_all) / min_all * 100.0
        de_h = 0.5 * (epss[1] - epss[0]) if len(epss) > 1 else 0.5
        im = ax.imshow(
            grid, origin="lower", aspect="auto", cmap="magma_r",
            vmin=vmin_pct, vmax=vmax_pct,
            extent=[thetas[0] - 0.01, thetas[-1] + 0.01, epss[0] - de_h, epss[-1] + de_h],
        )
        ax.set_yticks(epss)
        # Annotate cells within 10% of global min
        for ei, ev in enumerate(epss):
            for ti, tv in enumerate(thetas):
                val = grid[ei, ti]
                if np.isfinite(val) and val <= 12.0:
                    ax.text(tv, ev, f"+{val:.0f}%", ha="center", va="center",
                            color="black" if val < 14 else "white", fontsize=6.8, fontweight="bold")
        ax.set_title(f"{row_label} | w0/w1 = {wv}", fontsize=9.2, fontweight="bold")
        ax.set_xlabel("θ (deg)")
        if wv == 0.7:
            ax.set_ylabel("Dielectric ε")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="ΔNLL (%)")

    for j, wv in enumerate((0.7, 0.8, 0.9)):
        _plot_slice(fig.add_subplot(gs[0, j]), wong_rec, wv, "Wong 2020 fig1c", vmax_pct=40.0)
        _plot_slice(fig.add_subplot(gs[1, j]), oh_rec, wv, "Oh 2021 fig1c", vmax_pct=25.0)

    # Row 3: 1D profile-likelihood curves (theta, eps, w0/w1) comparing Wong, Oh, Choi, and QMC
    curves = [
        ("Wong 2020", ident["wong2020_fig1c_low"], "#1f77b4", "o-"),
        ("Oh 2021", ident["oh2021_fig1c"], "#d62728", "s-"),
        ("Choi 2021", ident["choi2021_fig4a"], "#ff7f0e", "^-"),
        ("CT-QMC (0% str)", ident["qmc_cascade_plot_2"], "#2ca02c", "d--"),
    ]

    ax_t = fig.add_subplot(gs[2, 0])
    for lbl, idd, col, fmt in curves:
        d = idd["theta_profile"]["delta_nll_pct"]
        xs = sorted(float(k) for k in d)
        ys = [d[str(x)] for x in xs]
        ax_t.plot(xs, ys, fmt, color=col, lw=1.6, ms=4.5, label=lbl)
    ax_t.axhline(5.0, color="gray", ls=":", lw=0.9)
    ax_t.set(xlabel="Twist angle θ (deg)", ylabel="Profile ΔNLL (%)", title="1D Profile Identifiability: θ (Broad Valleys)")
    ax_t.legend(frameon=False, fontsize=7.2)
    ax_t.grid(alpha=0.25)

    ax_e = fig.add_subplot(gs[2, 1])
    for lbl, idd, col, fmt in curves:
        d = idd["eps_profile"]["delta_nll_pct"]
        # Plot even eps={4,6,8,10} (present on all w0/w1 slices) cleanly to avoid odd-eps grid-sparsity sawtooth
        xs = [4.0, 6.0, 8.0, 10.0]
        ys = [d[str(x)] for x in xs if str(x) in d]
        ax_e.plot(xs[:len(ys)], ys, fmt, color=col, lw=1.6, ms=5.0, label=lbl)
    ax_e.axhline(5.0, color="gray", ls=":", lw=0.9)
    ax_e.set_xticks([4, 6, 8, 10])
    ax_e.set(xlabel="Dielectric constant ε (even nodes, all w0/w1)", ylabel="Profile ΔNLL (%)", title="1D Profile Identifiability: ε (Sharper Minima)")
    ax_e.grid(alpha=0.25)

    ax_w = fig.add_subplot(gs[2, 2])
    for lbl, idd, col, fmt in curves:
        d = idd["w0w1_profile"]["delta_nll_pct"]
        xs = sorted(float(k) for k in d)
        ys = [d[str(x)] for x in xs]
        ax_w.plot(xs, ys, fmt, color=col, lw=1.6, ms=5.5, label=lbl)
    ax_w.axhline(5.0, color="gray", ls=":", lw=0.9)
    ax_w.set_xticks([0.7, 0.8, 0.9])
    ax_w.set(xlabel="Tunneling ratio w0/w1", ylabel="Profile ΔNLL (%)", title="1D Profile Identifiability: w0/w1")
    ax_w.grid(alpha=0.25)

    fig.suptitle("Task 3 — Full 3-Slice Parameter Identifiability Landscapes & 1D Profile Likelihoods",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.savefig(FIG_DIR / "fig7_task3_identifiability_landscapes.png")
    plt.close(fig)


def main() -> None:
    out_dir = Path("results/task3")
    bank = CascadeBank()
    blind = json.loads((out_dir / "blind_fits.json").read_text())
    qmc_fits = json.loads((out_dir / "qmc_bias_fits.json").read_text())

    w_rec = next(r for r in blind if r["label"] == "wong2020_fig1c_low_full")
    o_rec = next(r for r in blind if r["label"] == "oh2021_fig1c_full")
    c_rec = next(r for r in blind if r["label"] == "choi2021_fig4a_full")
    q_rec = next(r for r in qmc_fits if r["label"] == "qmc_thf_0strain_11.6K")

    # Reconstruct residuals
    ew = load_experiment_blind("wong2020", "fig1c_low_res")
    eo = load_experiment_blind("oh2021", "fig1c")
    ec = load_experiment_blind("choi2021natphys", "fig4a")
    q2 = load_qmc_cascade("cascade_plot_2")
    sel_w = np.abs(q2.w) <= 75.0
    sel_n = (q2.nu >= -3.75) & (q2.nu <= 3.75)
    qw = q2.w[sel_w][::2]
    qnu = q2.nu[sel_n][::3]
    qA = q2.A[np.ix_(sel_w, sel_n)][::2, ::3]

    panels = [
        ("Wong 2020 (~6 K)", reconstruct_fit_and_residual(w_rec, bank, ew["didv"], ew["bias"], ew["gate"], ew["v_cnp_nom"], ew["dv_nom"])),
        ("Oh 2021 (0.25 K)", reconstruct_fit_and_residual(o_rec, bank, eo["didv"], eo["bias"], eo["gate"], eo["v_cnp_nom"], eo["dv_nom"])),
        ("Choi 2021 (0.4 K)", reconstruct_fit_and_residual(c_rec, bank, ec["didv"], ec["bias"], ec["gate"], ec["v_cnp_nom"], ec["dv_nom"])),
        ("CT-QMC (11.6 K)", reconstruct_fit_and_residual(q_rec, bank, qA, qw, qnu, 0.0, 1.0)),
    ]

    res_json = {title: rec["stats"] for title, rec in panels}
    (out_dir / "residual_diagnostics.json").write_text(json.dumps(res_json, indent=2) + "\n")
    print("=== Experimental Residual Diagnostics ===")
    for title, st in res_json.items():
        print(f"  {title:18s}: r={st['warped_pearson_r']:.3f}, RMSE={st['rmse_norm']:.3f}, "
              f"PH-anti={st['ph_antisymmetric_var_frac']*100:.1f}%, "
              f"EF_mean={st['mean_residual_at_EF_abs4mV']:+.3f}, "
              f"relMSE(|V|<=6)={st['rel_mse_zero_bias_le6mV']:.2f}x, "
              f"relMSE(6-30)={st['rel_mse_mid_bias_6_30mV']:.2f}x, "
              f"relMSE(>30)={st['rel_mse_high_bias_gt30mV']:.2f}x, "
              f"relMSE(reset)={st['rel_mse_integer_reset_zone']:.2f}x")

    ident = {
        "wong2020_fig1c_low": compute_identifiability(w_rec),
        "oh2021_fig1c": compute_identifiability(o_rec),
        "choi2021_fig4a": compute_identifiability(c_rec),
        "qmc_cascade_plot_2": compute_identifiability(q_rec),
    }
    (out_dir / "identifiability_analysis.json").write_text(json.dumps(ident, indent=2) + "\n")
    print("\n=== Parameter Identifiability (5% / 10% ΔNLL Credible-Set Widths) ===")
    for name, d in ident.items():
        print(f"  {name:20s}: n<=5%={d['n_candidates_within_5pct']:2d}/86, n<=10%={d['n_candidates_within_10pct']:2d}/86 | "
              f"θ_5%={d['theta_profile']['within_5pct_values']} | "
              f"ε_5%={d['eps_profile']['within_5pct_values']} | "
              f"w_5%={d['w0w1_profile']['within_5pct_values']}")

    make_fig6_residuals(panels)
    print("Saved results/figures/fig6_task3_experimental_residuals.png")
    make_fig7_identifiability(w_rec, o_rec, c_rec, q_rec, ident)
    print("Saved results/figures/fig7_task3_identifiability_landscapes.png")


if __name__ == "__main__":
    main()
