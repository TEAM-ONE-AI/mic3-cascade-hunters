"""Figures for the 2-page report (docs/report.tex), in the Team One brand style.

Run from the repo root:  .venv/bin/python scripts/make_report_figures.py
Writes docs/figures/report_fig1_inverse.png and docs/figures/report_fig2_residuals.png
and prints every number drawn in the figures so the captions can be checked against them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

if Path("./data/hf_cache").exists():
    os.environ.setdefault("CASCADE_HUNTERS_DATA", "./data/hf_cache")

import cascade_hunters as ch  # noqa: E402
from mic3.blind_fit import load_experiment_blind  # noqa: E402
from mic3.forward_fast import CascadeBank, _GH_W, _GH_X, render_multiscale_nb  # noqa: E402
from mic3.qmc import load_qmc_cascade  # noqa: E402

OUT = Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- Team One tokens (Paper theme)
PAPER, INK, MUTED, RULE = "#F4F2EC", "#0E110F", "#565C58", "#D6D2C7"
GREEN, OCHRE, SLATE = "#1F5A3D", "#9A5B12", "#35557A"
CM_INK = LinearSegmentedColormap.from_list("ink", [PAPER, "#D6D4CC", "#8F9590", "#2E3430", INK])
CM_DIV = LinearSegmentedColormap.from_list("div", ["#22384F", SLATE, PAPER, OCHRE, "#6B3E0A"])

for f in list(Path.home().glob(".local/share/fonts/geist/*.otf")) + list(
        Path.home().glob(".local/share/fonts/newsreader/Newsreader16pt-*.ttf")):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "Geist", "font.size": 7.5,
    "axes.labelsize": 7.5, "axes.titlesize": 7.5, "axes.titleweight": "medium",
    "axes.labelcolor": MUTED, "axes.edgecolor": RULE, "axes.linewidth": 0.6,
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 4,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False, "legend.fontsize": 6.5,
    "mathtext.fontset": "custom", "mathtext.it": "Newsreader 16pt:italic", "mathtext.rm": "Geist",
})


def _norm_cols(M: np.ndarray) -> np.ndarray:
    M = np.clip(M, 0.0, None)
    return M / (M.mean(axis=0, keepdims=True) + 1e-12)


def _render(rec: dict, bank: CascadeBank, bias, gate, robust: bool) -> np.ndarray:
    ent = bank.by_name[rec["map_cascade"]]
    Af, Ac = bank.ensure_multiscale(ent)
    bp = rec["best_params"]
    L = render_multiscale_nb(Af, Ac, bank.sigma_grid, ent.tnu, ent.w0, ent.dw, bias, gate,
                             bp["V_cnp"], bp["dV_per_nu"], bp["c_nl"], bp["dE0"], bp["gamma_tip"],
                             bp["sigma_E_eff"], bp["sigma_nu"], bp["r_cf"], _GH_X, _GH_W, robust)
    u = bias / 100.0
    return np.exp(bp["tau_b1"] * u + bp["tau_b2"] * u * u)[:, None] * L


def _map(ax, x, y, M, cmap, vmin, vmax):
    im = ax.pcolormesh(x, y, M.T, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(RULE)
    return im


# ---------------------------------------------------------------- Figure 1
def fig1(bank: CascadeBank) -> None:
    abl = json.loads(Path("results/task2/ablation_3way.json").read_text())
    dev_ans = ch.dev_answers()
    pid = next(p for p, a in sorted(dev_ans.items()) if a["level"] == "hard" and a["profile"] == "mixed")
    pe = ch.load_pseudo(pid, "dev")
    rec = next(r for r in json.loads(Path("results/task2/dev_raw.json").read_text()) if r["id"] == pid)
    Y = _norm_cols(pe["didv"])
    P = _norm_cols(_render(rec, bank, pe["bias"], pe["gate"], False))
    R = Y - P
    yc, pc = (Y - Y.mean()).ravel(), (P - P.mean()).ravel()
    r = float(yc @ pc / (np.linalg.norm(yc) * np.linalg.norm(pc)))
    print(f"[fig1] example {pid}: truth {dev_ans[pid]['cascade']}  fit {rec['map_cascade']}  r = {r:.3f}")
    print(f"[fig1] residual RMS / map RMS = {np.sqrt(np.mean(R**2)) / np.sqrt(np.mean(Y**2)):.3f};"
          f"  residual 98th pct |R| = {np.percentile(np.abs(R), 98):.2f} vs map 98.5th pct = {np.percentile(Y, 98.5):.2f}")

    fig = plt.figure(figsize=(7.1, 1.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.2, 1, 1, 1], wspace=0.36)

    ax = fig.add_subplot(gs[0])
    methods = [("baseline", "Baseline", OCHRE), ("feature_ml_model_b", "Feature model", SLATE),
               ("forward_inverse_model_a", "Inverse solver (ours)", GREEN)]
    for i, (k, lab, col) in enumerate(methods):
        d, s = abl["heldout_dev_n60"][k]["overall"], abl["synthetic_n240"][k]["overall"]
        ax.bar([i - 0.19], [d], 0.36, color=col)
        ax.bar([i + 0.19], [s], 0.36, color=col, alpha=0.45)
        ax.text(i - 0.19, d - 0.008, f"{d:.3f}", ha="center", va="top", fontsize=5.2, color=PAPER,
                family="Geist Mono", rotation=90)
        print(f"[fig1] {lab}: dev {d:.4f}  synthetic {s:.4f}")
    ax.set_xticks(range(3), ["Baseline", "Feature\nmodel", "Inverse\nsolver"])
    ax.set_ylim(0.7, 1.06)
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Challenge score")
    ax.grid(axis="y", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title("a  Challenge score")

    vmax = float(np.percentile(Y, 98.5))
    rv = float(np.percentile(np.abs(R), 98))
    panels = [(Y, CM_INK, 0, vmax, "b  Measured (hard)"),
              (P, CM_INK, 0, vmax, "c  Forward-model fit"),
              (R, CM_DIV, -rv, rv, "d  Residual b − c")]
    for j, (M, cm, lo, hi, ttl) in enumerate(panels):
        ax = fig.add_subplot(gs[j + 1])
        im = _map(ax, pe["bias"], pe["gate"], M, cm, lo, hi)
        ax.set_title(ttl)
        ax.set_xlabel("Bias (mV)")
        if j == 0:
            ax.set_ylabel("Gate voltage (V)")
        else:
            ax.set_yticklabels([])
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, colors=MUTED, width=0.4, length=1.5)
    fig.savefig(OUT / "report_fig1_inverse.png")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2
def fig2(bank: CascadeBank) -> None:
    blind = json.loads(Path("results/task3/blind_fits.json").read_text())
    qfits = json.loads(Path("results/task3/qmc_bias_fits.json").read_text())
    diag = json.loads(Path("results/task3/residual_diagnostics.json").read_text())
    cv = json.loads(Path("results/task3/feature_ablations_and_extensions.json").read_text())
    q2 = load_qmc_cascade("cascade_plot_2")
    sw, sn = np.abs(q2.w) <= 75.0, (q2.nu >= -3.75) & (q2.nu <= 3.75)
    qw, qnu, qA = q2.w[sw][::2], q2.nu[sn][::3], q2.A[np.ix_(sw, sn)][::2, ::3]

    sets = []
    for lab, key, ex in [("Wong 2020", "wong2020_fig1c_low_full", ("wong2020", "fig1c_low_res")),
                         ("Oh 2021", "oh2021_fig1c_full", ("oh2021", "fig1c")),
                         ("Choi 2021", "choi2021_fig4a_full", ("choi2021natphys", "fig4a"))]:
        e = load_experiment_blind(*ex)
        rec = next(r for r in blind if r["label"] == key)
        nu = (e["gate"] - e["v_cnp_nom"]) / e["dv_nom"]
        Y = _norm_cols(e["didv"])
        P = _norm_cols(_render(rec, bank, e["bias"], e["gate"], True))
        sets.append((lab, e["bias"], nu, Y, Y - P))
    rq = next(r for r in qfits if r["label"] == "qmc_thf_0strain_11.6K")
    Yq = _norm_cols(qA)
    Pq = _norm_cols(_render(rq, bank, qw, qnu, True))
    sets.append(("CT-QMC (theory)", qw, qnu, Yq, Yq - Pq))
    for (lab, *_), k in zip(sets, diag):
        print(f"[fig2] {lab}: diag key '{k}': mean residual |V|<=4 mV = {diag[k]['mean_residual_at_EF_abs4mV']}, "
              f"PH-antisym frac = {diag[k]['ph_antisymmetric_var_frac']}, r = {diag[k]['warped_pearson_r']}")

    fig = plt.figure(figsize=(7.1, 1.6))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.15], wspace=0.38)
    rv = 2.0
    for j, (lab, b, nu, Y, R) in enumerate(sets):
        a1 = fig.add_subplot(gs[0, j])
        im = _map(a1, b, nu, R, CM_DIV, -rv, rv)
        a1.axvline(0, color=INK, lw=0.4, ls=(0, (2, 2)))
        a1.set_title(f"{'abcd'[j]}  {lab}")
        a1.set_xlabel("Energy (meV)" if lab.startswith("CT-QMC") else "Bias (mV)")
        if j == 0:
            a1.set_ylabel(r"Filling $\nu$")
    pos = a1.get_position()
    cax = fig.add_axes([pos.x1 + 0.008, pos.y0, 0.007, pos.height])
    cb = fig.colorbar(im, cax=cax, ticks=[-2, -1, 0, 1, 2])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, colors=MUTED, width=0.4, length=1.5)

    ax = fig.add_subplot(gs[0, 4])
    rows = {r["dataset"]: r["modes"] for r in cv["minimal_physics_extensions_cv"]}
    names = [("wong2020", "Wong"), ("oh2021", "Oh"), ("choi2021natphys", "Choi")]
    for i, (k, lab) in enumerate(names):
        b0 = rows[k]["base_symmetric"]["mean_val_r"]
        b1 = rows[k]["plus_strain_pseudogap"]["mean_val_r"]
        ax.bar(i - 0.19, b0, 0.36, color=OCHRE, label="fitted model" if i == 0 else None)
        ax.bar(i + 0.19, b1, 0.36, color=GREEN, label="+ pseudogap terms" if i == 0 else None)
        for x, v, c in ((i - 0.19, b0, OCHRE), (i + 0.19, b1, GREEN)):
            ax.text(x, v - 0.012, f"{v:.2f}", ha="center", va="top", fontsize=5.2, color=PAPER,
                    family="Geist Mono", rotation=90)
        print(f"[fig2] CV {lab}: base {b0:.3f} -> +pseudogap/asym {b1:.3f}")
    ax.set_xticks(range(3), [n for _, n in names])
    ax.set_ylim(0, 0.72)
    ax.legend(loc="upper left", fontsize=6, handlelength=1, borderaxespad=0.1)
    ax.set_ylabel(r"Held-out correlation $r$", labelpad=1)
    ax.grid(axis="y", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title("e  Held-out fit")
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.spines["right"].set_visible(True)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "report_fig2_residuals.png")
    plt.close(fig)


if __name__ == "__main__":
    bank = CascadeBank()
    fig1(bank)
    fig2(bank)
    print("wrote", sorted(p.name for p in OUT.glob("report_fig*.png")))
