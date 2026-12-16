"""Generate a crisp 5-slide 16:9 HD presentation deck (`docs/slides/slide1..5.png` + `docs/Cascade_Hunters_Slides.pdf`)
synced 1-to-1 with `docs/VIDEO_SCRIPT.md` and our 4 Hero Figures (`results/figures/hero/hero1..hero4.png`).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

SLIDES_DIR = Path("docs/slides")
SLIDES_DIR.mkdir(parents=True, exist_ok=True)
HERO_DIR = Path("results/figures/hero")

NAVY = "#102837"
TEAL = "#0E6B6E"
GOLD = "#E4AC4D"
CREAM = "#FAF9F5"
SLATE = "#334155"
LIGHT_BOX = "#EAF2F6"


def _make_slide_base(
    slide_num: int,
    kicker: str,
    title: str,
    badge_text: str,
    footer_left: str,
    dark: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120)  # 1920x1080 exact 16:9 HD
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    bg = NAVY if dark else CREAM
    ax.add_patch(patches.Rectangle((0, 0), 16, 9, facecolor=bg, edgecolor="none"))

    if not dark:
        # Top navy header bar
        ax.add_patch(patches.Rectangle((0, 7.65), 16, 1.35, facecolor=NAVY, edgecolor="none"))
        ax.add_patch(patches.Rectangle((0, 7.58), 16, 0.07, facecolor=GOLD, edgecolor="none"))
        ax.text(0.55, 8.63, kicker, color="#7CE0D3", fontsize=11.0, fontweight="bold", va="center")
        ax.text(0.55, 8.05, title, color="white", fontsize=17.8, fontweight="bold", va="center")
        # Right badge pill (cleanly separated from title)
        ax.add_patch(patches.FancyBboxPatch(
            (12.25, 8.02), 3.25, 0.56,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=TEAL, edgecolor="#7CE0D3", linewidth=1.2,
        ))
        ax.text(13.875, 8.30, badge_text, color="white", fontsize=9.8, fontweight="bold", ha="center", va="center")
        # Footer
        ax.plot([0.55, 15.45], [0.58, 0.58], color="#CBD5E1", lw=1.0)
        ax.text(0.55, 0.30, footer_left, color=SLATE, fontsize=10.0, va="center")
        ax.text(15.45, 0.30, f"Slide {slide_num} / 5   •   github.com/edudc/mic3-cascade-hunters",
                color=SLATE, fontsize=10.0, ha="right", va="center")
    return fig, ax


def _place_hero_image(fig: plt.Figure, img_path: Path, rect: list[float]) -> None:
    img = mpimg.imread(str(img_path))
    ax_img = fig.add_axes(rect)
    ax_img.imshow(img)
    ax_img.axis("off")


def _add_takeaway_strip(ax: plt.Axes, bullets: list[tuple[str, str]], y: float = 0.78, h: float = 1.05) -> None:
    n = len(bullets)
    gap = 0.28
    total_w = 14.90
    card_w = (total_w - gap * (n - 1)) / n
    for i, (head, body) in enumerate(bullets):
        x0 = 0.55 + i * (card_w + gap)
        ax.add_patch(patches.FancyBboxPatch(
            (x0, y), card_w, h,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=LIGHT_BOX, edgecolor="#B8CFD9", linewidth=1.1,
        ))
        ax.add_patch(patches.Rectangle((x0, y + 0.08), 0.09, h - 0.16, facecolor=TEAL, edgecolor="none"))
        ax.text(x0 + 0.22, y + h - 0.28, head, color=NAVY, fontsize=12.0, fontweight="bold", va="center")
        ax.text(x0 + 0.22, y + 0.34, body, color=SLATE, fontsize=10.3, va="center")


def build_slides() -> list[plt.Figure]:
    figs: list[plt.Figure] = []

    # Slide 1 — Hook & The Problem (0:00 - 0:22)
    f1, ax1 = _make_slide_base(
        1,
        "MIC HACKATHON 3  •  CHALLENGE 2.3  •  0:00 – 0:22",
        "Cascade Hunters: Inverting the Simulator, Finding the Missing Physics",
        "THF f/c Model  •  Tasks 1–3",
        "Task 1: Unified cascade features across 86 DMFT+IPT, 6 CT-QMC & 9 real STM/compressibility datasets",
    )
    _place_hero_image(f1, HERO_DIR / "hero1_problem_overview.png", [0.032, 0.225, 0.936, 0.585])
    _add_takeaway_strip(ax1, [
        ("Two Gaps to Cross", "Instrument warping (simulator ↔ measurement)\n+ solver & physics gaps (theory ↔ nature)"),
        ("IPT vs. CT-QMC (cascade_plot_2)", "IPT overestimates energy scales by 1.84–1.96×,\nshrinks pinned width by 44%, depins 0.11 ν early"),
        ("Threshold-Invariant Hierarchy", "CT-QMC (0.41–0.73) > IPT (0.29–0.46)\n>> Real STM (0.01–0.17) across 2–6 meV"),
    ])
    figs.append(f1)

    # Slide 2 — Task 2 Exact Forward Inversion & Calibration (0:22 - 0:50)
    f2, ax2 = _make_slide_base(
        2,
        "TASK 2  •  SCORED IDENTIFICATION & UNCERTAINTY  •  0:22 – 0:50",
        "From Shared Feature Space (0.983) to Exact Forward Inversion (1.000)",
        "60/60 Held-Out Dev  •  240/240 Synth",
        "Zero leakage from dev: calibrated strictly on independent synthetic cascades (n=240, α_eff=18)",
    )
    _place_hero_image(f2, HERO_DIR / "hero2_task2_performance_calibration.png", [0.035, 0.225, 0.930, 0.585])
    _add_takeaway_strip(ax2, [
        ("Machine-Precision Inversion", "Numba forward operator (<2e-15 rel. L2),\nsetpoint glitch cancellation + closed-form τ(V)"),
        ("Unambiguous Test Separation", "240/240 valid test rows; min NLL2/NLL1 = 3.13×,\nmedian 36.7× (203/240 ≥ 10×), zero stuck fits"),
        ("200-Map Unseen Calibration", "100% non-floor σ; Leave-Node-Out 1.00 95%-cov;\nhonest ε discretization gap on coarse Δε=2"),
    ])
    figs.append(f2)

    # Slide 3 — Task 3 Dense 18-Point Off-Grid Wong-Oh Discovery (0:50 - 1:25)
    f3, ax3 = _make_slide_base(
        3,
        "TASK 3 & STRETCH GOAL  •  18-POINT OFF-GRID tbg-ipt  •  0:50 – 1:25",
        "Shared-Device Discovery: Dense Off-Grid Mini-Grid Reconciles Wong & Oh",
        "18 New Off-Grid Runs  •  105 Blind Cands",
        "Strictly blind fits (isolated from twist_angle_deg) + leak-free all-105-candidate 4-fold contiguous CV",
    )
    _place_hero_image(f3, HERO_DIR / "hero3_wong_oh_dense_landscape_cv.png", [0.025, 0.225, 0.950, 0.585])
    _add_takeaway_strip(ax3, [
        ("Shared (θ≈1.08°, w=0.70, ε∈[5, 5.5])", "offgrid ε=5 is #1/105 on Wong (−2.1% vs grid)\n& #4/105 on Oh; halves Model A penalty"),
        ("Leak-Free Contiguous-Block CV", "Dense grid improves shared Models A & B,\nwhile Model C (shared w=0.70) still leads (0.732)"),
        ("Feature-Driving Ablations", "Masking |V|>25 mV shifts ε (4→8, 6→9);\nmasking integer resets collapses w0/w1"),
    ])
    figs.append(f3)

    # Slide 4 — Missing Physics in Nature (1:25 - 1:50)
    f4, ax4 = _make_slide_base(
        4,
        "TASK 3  •  RESIDUAL DECOMPOSITION & MINIMAL PHYSICS CV  •  1:25 – 1:50",
        "Why Even CT-QMC Misses Nature: Opposite-Sign Zero-Bias Residuals",
        "Pseudogap Doubles Held-Out CV r",
        "Zero-refit 4-fold contiguous CV proves 3 constrained physics params double out-of-sample correlation",
    )
    _place_hero_image(f4, HERO_DIR / "hero4_missing_physics_residuals_and_extensions.png", [0.025, 0.225, 0.950, 0.585])
    _add_takeaway_strip(ax4, [
        ("Opposite-Sign Zero-Bias Error", "Symmetric CT-QMC: +1.18 red Kondo ridge;\nReal STM (Wong/Oh/Choi): −0.52/−0.55/−0.37 dip"),
        ("Broken PH Symmetry in Nature", "12.4%–46.4% PH-antisymmetric residual variance\nvs. only 1.5% in symmetric CT-QMC"),
        ("Out-of-Sample CV Validation", "+3 params (zero-bias pseudogap + PH strain):\nWong r 0.18→0.45, Oh r 0.28→0.51 (RMSE −18%)"),
    ])
    figs.append(f4)

    # Slide 5 — Closing & Reproducibility (1:50 - 2:00)
    f5, ax5 = _make_slide_base(5, "", "", "", "", dark=True)
    ax5.add_patch(patches.Rectangle((0, 8.88), 16, 0.12, facecolor=GOLD, edgecolor="none"))
    ax5.text(0.8, 8.15, "CASCADE HUNTERS  •  CHALLENGE 2.3 SUMMARY", color="#7CE0D3", fontsize=13.0, fontweight="bold")
    ax5.text(0.8, 7.35, "Exact Forward Inversion, Shared-Device Off-Grid Discovery,\nand the Missing Zero-Bias Physics of Magic-Angle Graphene",
             color="white", fontsize=25.0, fontweight="bold", va="top")

    # 4 crisp summary metric cards
    cards = [
        ("1.000", "Held-Out Dev (60/60)\n240/240 Synthetic  •  240 Test"),
        ("22 Runs", "Off-Grid tbg-ipt Sweeps\n#1/105 on Wong (−2.1% NLL)"),
        ("2.0× r", "Held-Out CV Gain (+Pseudogap)\nWong 0.18→0.45  •  Oh 0.28→0.51"),
        ("15 / 15", "Pytest Passing  •  Fresh-Clone\npip install -e \".[dev]\""),
    ]
    cw = 3.35
    gap = 0.33
    for i, (big, sub) in enumerate(cards):
        x0 = 0.8 + i * (cw + gap)
        ax5.add_patch(patches.FancyBboxPatch(
            (x0, 3.65), cw, 2.25,
            boxstyle="round,pad=0.05,rounding_size=0.16",
            facecolor="#17384C", edgecolor="#3B7A8C", linewidth=1.4,
        ))
        ax5.text(x0 + cw / 2, 5.15, big, color=GOLD, fontsize=30.0, fontweight="bold", ha="center", va="center")
        ax5.text(x0 + cw / 2, 4.22, sub, color="#E2EDF2", fontsize=11.0, ha="center", va="center")

    # Bottom reproduction / repo callout
    ax5.add_patch(patches.FancyBboxPatch(
        (0.8, 1.20), 14.4, 1.75,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        facecolor="#0A1B26", edgecolor=TEAL, linewidth=1.5,
    ))
    ax5.text(1.25, 2.40, "Public Code, Submission, 2-Page Report & Reproducibility Notebook", color="#7CE0D3", fontsize=14.0, fontweight="bold")
    ax5.text(1.25, 1.75, "https://github.com/edudc/mic3-cascade-hunters   •   submissions/submission.csv   •   docs/Cascade_Hunters_Report.pdf",
             color="white", fontsize=12.5, family="monospace")
    ax5.text(15.2, 0.50, "Thank you!  •  MIC Hackathon 3 — Challenge 2.3", color="#94A3B8", fontsize=11.5, ha="right")
    figs.append(f5)

    return figs


def main() -> None:
    figs = build_slides()
    pdf_path = Path("docs/Cascade_Hunters_Slides.pdf")
    with PdfPages(pdf_path) as pdf:
        for idx, fig in enumerate(figs, start=1):
            png_path = SLIDES_DIR / f"slide{idx}.png"
            fig.savefig(png_path, dpi=120)  # 1920x1080 exact HD
            pdf.savefig(fig, dpi=150)
            plt.close(fig)
            print(f"Saved {png_path}", flush=True)
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
