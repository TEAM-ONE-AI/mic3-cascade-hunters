# Cascade Hunters — Teaching AI to Read Magic-Angle Graphene (MIC Hackathon 3, Challenge 2.3)

End-to-end physics-informed cascade analysis, Bayesian forward-model inverse solver (**`1.000` held-out `dev`**, **`240/240` synthetic**), 200-map multi-level unseen off-grid uncertainty calibration, strictly blind real-STM exploration with **18-point targeted off-grid `tbg-ipt` simulations**, leak-free all-105-candidate contiguous-block CV, controlled feature-masking ablations, and out-of-sample minimal-physics residual validation.

See **[REPORT.md](REPORT.md)** for the 2-page scientific report, **[docs/VIDEO_SCRIPT.md](docs/VIDEO_SCRIPT.md)** for the 2-minute presentation script & storyboard, and **[notebooks/reproduce.ipynb](notebooks/reproduce.ipynb)** for the interactive walkthrough.

## Headline Results

| Evaluation Suite | Metric | Baseline | Feature-ML (Model B) | Forward Inverse (Model A, ours) |
|---|---|---:|---:|---:|
| **Official Held-Out `dev` (`n=60`)** | Weighted near-hit / exact | `0.833` | `0.983` | **`1.000`** (`60/60` exact, `1.00` 2σ cov) |
| **Independent Synthetic (`n=240`)** | Weighted near-hit / exact | `0.856` | `0.979` | **`1.000`** (`240/240` exact, `1.00` 2σ cov) |
| **Leave-Node-Out (`n=48`, 6 nodes)** | Near-hit / 95% all-3 cov | — | — | **`1.000` near / `1.00` 95% cov** (`100%` non-floor σ) |
| **Unseen Off-Grid (`n=152`, 19 pts)** | Near-hit / 95% cov (θ / w / ε) | — | — | **`0.704` near / `0.88` θ, `0.77` w, `0.64` ε** (`100%` non-floor σ) |
| **Hidden `test` (`n=240`)** | `submissions/submission.csv` | `0.842` (pub.) | `97.9%` near w/ A | **`240/240` valid**, median `NLL2/NLL1 = 16–69×` (min `3.13×`) |

- **Task 1 (Theory vs. Experiment — Hero Fig. 1):** Benchmarked all 86 DMFT+IPT cascades, 6 CT-QMC references (`cascade_plot_1..6`, `temperature_plot_1..3`), and 9 real spectral/compressibility datasets. At the nominal THF reference (`cascade_plot_2`, $0\%$ strain, $11.6\text{ K}$), IPT overestimates energy scales by **1.84–1.96×** and shrinks inner pinned width by **44%**. Pinning threshold sweeps (`2..6 meV`) preserve **`CT-QMC (0.41–0.73) > IPT (0.29–0.46) >> Real STM (0.01–0.17)`** at every threshold.
- **Task 3 (Dense 18-Point Off-Grid Wong–Oh Discovery & Feature Drivers — Hero Fig. 3):** Computing a complete 18-point off-grid `tbg-ipt` mini-grid (`θ ∈ {1.04, 1.06, 1.08}°`, `ε ∈ {4.5, 5.0, 5.5}`, `w0/w1 ∈ {0.70, 0.75}`, `T = 11.6 K`, `36–39/39` converged) shows both independent landscapes converging onto `(θ ≈ 1.08°, w0/w1 = 0.70, ε ∈ [5.0, 5.5])`: `offgrid_th1.08_w0.7_eps5_T11.6` ranks **`#1/105` on Wong (`−2.1%` vs. best 86-grid)** and **`#4/105` on Oh (`+4.2%`)**; `offgrid_th1.08_w0.7_eps5.5_T11.6` ranks **`#4/105` on Wong** and **`#2/105` on Oh (`+2.9%`)**. Leak-free all-105-candidate 4-fold contiguous CV confirms the dense grid improves shared Models A/B while Model C (shared `w0/w1 = 0.70`, independent `ε, θ`) still yields the lowest held-out shape RMSE (`0.732`). Controlled masking ablations prove high-energy branches (`|V| > 25 mV`) pin `ε` and integer resets distinguish `w0/w1`.
- **Task 3 (Missing Physics Validated Out-of-Sample — Hero Fig. 4):** Real STM maps show an **opposite-sign zero-bias residual** (`EF mean = −0.52 / −0.55 / −0.37`) compared to CT-QMC (`+1.18`), plus `12–46%` PH-antisymmetric variance. On zero-refit 4-fold contiguous CV, adding 2 constrained zero-bias pseudogap parameters + 1 PH strain shift **doubles held-out correlation on Wong (`0.18 → 0.45`) and Oh (`0.28 → 0.51`)**.

## Fresh-Clone Installation (Zero Local Assumptions)

Works on any Linux/macOS machine with Python 3.11+. When `CASCADE_HUNTERS_DATA` is unset, `cascade-hunters` automatically downloads and caches the public Hugging Face dataset (`omniscale-ai/cascade-hunters`).

```bash
git clone https://github.com/edudc/mic3-cascade-hunters.git
cd mic3-cascade-hunters
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

*(Optional: if you already have a local dataset cache, set `export CASCADE_HUNTERS_DATA=/path/to/hf_cache`.)*

## End-to-End Reproduction

### A. Core Scored Pipeline & Standard Analysis (No External `tbg-ipt` Required)

```bash
# 1. Unit & physics sanity tests (forward exactness < 2e-15, synthetic recovery, QMC/feature checks)
pytest -q

# 2. Task 1: Theory (86 IPT & 6 CT-QMC) vs. Real Experiment feature comparison
python scripts/task1_compare.py

# 3. Task 2: Synthetic calibration, held-out dev eval, 3-way ablation & test submission
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task2_benchmark.py --mode all --workers 12
PYTHONPATH=. python scripts/task2_ablation_ml.py
python -m cascade_hunters.score submissions/dev_predictions.csv

# 4. Task 3 (86-grid): Blind real-STM fits, QMC bias, joint Wong-Oh CV, residuals, feature & pseudogap ablations
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task3_explore.py --workers 10
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task3_physical_analysis.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task3_joint_wong_oh.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task3_feature_ablations.py
python scripts/task3_residuals_and_identifiability.py
python scripts/generate_figures.py
```

### B. Off-Grid `tbg-ipt` Simulations, Leak-Free All-105-Candidate CV, 200-Map Calibration & Hero Figures

Binary off-grid `.npz` spectra (`results/offgrid/*.npz`, ~5 MB each) are excluded from Git while their convergence metadata (`results/offgrid/*.json`) and all downstream JSON/figure artifacts are version-controlled. To regenerate the off-grid `.npz` files from scratch, clone [`tbg-ipt`](https://github.com/omniscale-ai/tbg-ipt) and point `TBG_IPT_DIR` to it:

```bash
git clone https://github.com/omniscale-ai/tbg-ipt.git ../tbg-ipt
export TBG_IPT_DIR=../tbg-ipt

# 1. Compute initial 8 off-grid sweeps + full 18-point targeted Wong-Oh mini-grid (~40 min on 24 cores)
python scripts/run_offgrid_ipt.py --nproc 12
python scripts/run_targeted_18grid.py --max-parallel 2 --nproc 12

# 2. Evaluate off-grid sweeps, leak-free all-105-candidate CV, 200-map calibration & stress test
python scripts/evaluate_offgrid.py
PYTHONPATH=. OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task3_strict_cv_all.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task2_uncertainty_calibration.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python scripts/task2_stress_test.py

# 3. Regenerate the 4 Hero presentation figures (results/figures/hero/hero1..hero4.png)
PYTHONPATH=. python scripts/generate_hero_figures.py
```

## Repository Layout

- `src/mic3/` — Core package: `qmc.py`, `features.py`, `forward_fast.py` (Numba forward operator), `inverse.py` (4-stage Bayesian inverse solver), `feature_model.py` (Feature-ML ablation), `blind_fit.py` (strictly blind real-STM fitter), `mlflow_utils.py`
- `scripts/` — Reproducible pipelines for Tasks 1–3, off-grid sweeps (`run_offgrid_ipt.py`, `run_targeted_18grid.py`), leak-free all-candidate CV (`task3_strict_cv_all.py`), 200-map calibration (`task2_uncertainty_calibration.py`), feature/pseudogap ablations (`task3_feature_ablations.py`), and figure generators (`generate_figures.py`, `generate_hero_figures.py`)
- `results/figures/hero/` — 4 Hero Presentation Figures (`hero1..hero4.png`) + `results/figures/fig1..fig8.png`
- `results/{task1,task2,task3,offgrid}/` — Saved quantitative JSON/CSV metrics and off-grid convergence metadata
- `submissions/submission.csv` — Final validated 240-row test submission (`id,theta,eps,w0w1,theta_sigma,eps_sigma,w0w1_sigma`)
- `tests/` — Pytest unit and physics sanity suite (`15` tests)
- `REPORT.md`, `docs/VIDEO_SCRIPT.md`, `notebooks/reproduce.ipynb` — Scientific report, 2-minute video script & storyboard, and interactive notebook
