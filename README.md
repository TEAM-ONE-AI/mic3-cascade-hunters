# TEAM ONE — Cascade Hunters: Teaching AI to Read Magic-Angle Graphene

[![Code license: AGPL v3](https://img.shields.io/badge/license-AGPL_v3-blue.svg)](LICENSE)
[![Content license: CC BY-SA 4.0](https://img.shields.io/badge/content-CC_BY--SA_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/4.0/)

**MIC Hackathon 3 — Challenge 2.3**

Read our 2-page scientific report in **[docs/Cascade_Hunters_Report.pdf](docs/Cascade_Hunters_Report.pdf)**, explore the interactive walkthrough in **[notebooks/reproduce.ipynb](notebooks/reproduce.ipynb)**, and inspect our final scored predictions in **[submissions/submission.csv](submissions/submission.csv)**.

## Headline Results

| Evaluation Suite | Metric | Official Baseline | Feature-ML (ours) | Bayesian Forward Inverse (ours) |
|---|---|---:|---:|---:|
| **Held-Out `dev` (`n=60`)** | Weighted near-hit / exact | `0.833` | `0.983` | **`1.000`** (`60/60` exact, `1.00` 2σ cov) |
| **Independent Synthetic (`n=240`)** | Weighted near-hit / exact | `0.856` | `0.979` | **`1.000`** (`240/240` exact, `1.00` 2σ cov) |
| **Leave-Node-Out (`n=48`, 6 nodes)** | Near-hit / 95% all-3 cov | — | — | **`1.000` near / `1.00` 95% cov** (`100%` non-floor σ) |
| **Unseen Off-Grid (`n=152`, 19 pts)** | Near-hit / 95% cov (θ / w / ε) | — | — | **`0.704` near / `0.88` θ, `0.77` w, `0.64` ε** (`100%` non-floor σ; θ is off-grid in only 8 of the 152 maps, so the θ figure is weak evidence, and ε error bars are too narrow between grid points) |
| **Hidden `test` (`n=240`)** | `submissions/submission.csv` | — | — | **`240/240` valid rows**; runner-up/winner `NLL` ratio min `3.13×`, median `36.7×` (separation only; test accuracy is scored by the organisers) |

- **Task 1 (Theory vs. Experiment):** Unified cascade feature extraction across all 86 DMFT+IPT cascades, 6 CT-QMC references, and 9 real experimental maps/compressibility datasets (`results/figures/fig1..fig2.png`). At one matched setting (θ = 1.05°, ε = 6, w0/w1 = 0.8, 11.6 K; CT-QMC `cascade_plot_2`), fast IPT overestimates the cascade branch energy by **1.84×** and the Hubbard splitting at charge neutrality by **1.96×**, and its zero-energy pinned window is **44%** narrower. Across five grid points the branch-energy ratio ranges from `1.24` (ε = 10) to `2.59` (ε = 4), so no single factor corrects IPT. The fraction of fillings pinned at the Fermi level is `0.01–0.17` for real maps, `0.29–0.46` for IPT and `0.41–0.73` for CT-QMC at every tolerance from `2` to `6 meV`.
- **Task 2 (Exact Forward Inversion & Stress-Tested Calibration):** Our Numba-accelerated 4-stage Bayesian inverse solver reimplements `cascade_hunters.forward.make_pseudo` (relative error `< 1e-12` in `tests/test_inverse.py`), analytically cancels tip glitches via the setpoint current, profiles smooth tunneling backgrounds, and reaches **`1.000` (`60/60` exact)** on held-out `dev` with zero leakage (`results/figures/fig3, fig8`).
- **Task 3 & Stretch Goal (Blind Real-STM Fits, 18 Off-Grid Simulations & Missing Physics):**
  - Strictly blind fits recover Wong 2020's twist angle (`1.06°` vs. published `1.06°`). For Oh 2021 the fit gives `1.08°` against a published `1.13°`, which lies outside the simulated range (`1.00–1.10°`). The dataset metadata list different angles (`1.06°` vs `1.13°`) and heterostrain (`0.2%` vs `0.4%`) for the two datasets that the challenge treats as one device. We have not resolved this.
  - Computing an **18-point targeted off-grid `tbg-ipt` mini-grid** (`θ ∈ {1.04, 1.06, 1.08}°`, `ε ∈ {4.5, 5.0, 5.5}`, `w0/w1 ∈ {0.70, 0.75}`, `36–39/39` converged) moves Wong 2020 and Oh 2021 toward a shared `(θ ≈ 1.08°, w0/w1 = 0.70, ε ≈ 5)` basin in-sample: our off-grid `ε = 5` cascade beats **all 86 supplied grid points on Wong (`2.1%` lower NLL)** and cuts the misfit penalty of forcing one shared answer from `8.2%` to `4.2%` (`results/figures/fig4, fig5, fig7`). Held-out 4-fold CV does not yet confirm a shared answer: separate fits for Wong and Oh still predict better (joint shape RMSE `0.73` vs `0.78`), with or without the new simulations.
  - Residual decomposition (`results/figures/fig6`) reveals an **opposite-sign zero-bias error**: symmetric CT-QMC has a positive excess peak (`+1.18`) where all three real STM maps tested (Wong, Oh, Choi) have a negative dip (`−0.37` to `−0.55`, column-normalised units) plus electron–hole asymmetry. Adding 3 constrained parameters (zero-bias pseudogap + asymmetry shift) raises held-out cross-validation correlation on Wong (`0.18 → 0.45`) and Oh (`0.28 → 0.51`), but not on Choi (`0.52 → 0.51`). We have not fitted CT-QMC to real maps, so we cannot yet say whether a better solver alone would close the gap.

## Fresh-Clone Installation

Works on any Linux/macOS machine with Python 3.10+. Upstream challenge code (`cascade-hunters`) is installed directly from GitHub via `pyproject.toml`, and the public Hugging Face dataset (`omniscale-ai/cascade-hunters`) downloads automatically when `CASCADE_HUNTERS_DATA` is unset.

```bash
git clone https://github.com/TEAM-ONE-AI/mic3-cascade-hunters.git
cd mic3-cascade-hunters
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

*(Optional: if you already have a local dataset cache, set `export CASCADE_HUNTERS_DATA=/path/to/hf_cache`.)*

## End-to-End Reproduction

### A. Core Scored Pipeline & Analysis (No External `tbg-ipt` Required)

```bash
# 1. Unit & physics sanity tests
pytest -q

# 2. Task 1: Theory (IPT & CT-QMC) vs. Real Experiment feature comparison
python scripts/task1_compare.py

# 3. Task 2: Synthetic calibration, held-out dev eval, 3-way ablation & test submission
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task2_benchmark.py --mode all --workers 12
PYTHONPATH=. python scripts/task2_ablation_ml.py
python -m cascade_hunters.score submissions/dev_predictions.csv

# 4. Task 3 (86-grid): Blind real-STM fits, joint Wong-Oh CV, residuals, feature & pseudogap ablations
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task3_explore.py --workers 10
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task3_physical_analysis.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task3_joint_wong_oh.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task3_feature_ablations.py
python scripts/task3_residuals_and_identifiability.py
python scripts/generate_figures.py
```

### B. Off-Grid `tbg-ipt` Simulations, All-105-Candidate CV & 200-Map Calibration

Large binary off-grid `.npz` spectra are excluded from Git while their convergence metadata (`results/offgrid/*.json`) and all downstream JSON/figure artifacts are version-controlled. To regenerate the off-grid `.npz` files from scratch, clone [`tbg-ipt`](https://github.com/omniscale-ai/tbg-ipt) and point `TBG_IPT_DIR` to it:

```bash
git clone https://github.com/omniscale-ai/tbg-ipt.git ../tbg-ipt
export TBG_IPT_DIR=../tbg-ipt

# 1. Compute initial off-grid sweeps + 18-point targeted Wong-Oh mini-grid (~40 min on 24 cores)
python scripts/run_offgrid_ipt.py --nproc 12
python scripts/run_targeted_18grid.py --max-parallel 2 --nproc 12

# 2. Evaluate off-grid sweeps, leak-free all-105-candidate CV, 200-map calibration & stress test
python scripts/evaluate_offgrid.py
PYTHONPATH=. OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task3_strict_cv_all.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task2_uncertainty_calibration.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task2_stress_test.py
```

## Repository Layout

- `docs/` — 2-page TEAM ONE scientific report ([Cascade_Hunters_Report.pdf](docs/Cascade_Hunters_Report.pdf) and LaTeX source [report.tex](docs/report.tex))
- `src/mic3/` — Core package (`qmc.py`, `features.py`, `forward_fast.py`, `inverse.py`, `feature_model.py`, `blind_fit.py`, `mlflow_utils.py`)
- `scripts/` — Reproducible scripts for Tasks 1–3, off-grid `tbg-ipt` sweeps, leak-free CV, 200-map calibration, feature/pseudogap ablations, and figures
- `results/` — Saved quantitative JSON/CSV metrics, off-grid convergence metadata, and per-task figures (`results/figures/fig1..fig8.png`)
- `submissions/` — Validated 240-row test submission ([submission.csv](submissions/submission.csv)) and held-out `dev` predictions ([dev_predictions.csv](submissions/dev_predictions.csv)); Task 3 blind fits of the real maps, one row per dataset and panel ([task3_real_fits.csv](submissions/task3_real_fits.csv), made by `scripts/make_task3_csv.py`: best grid point and posterior standard deviations)
- `tests/` — Pytest unit and physics verification suite (`test_features_qmc.py`, `test_inverse.py`)
- `notebooks/reproduce.ipynb` — End-to-end interactive summary notebook
