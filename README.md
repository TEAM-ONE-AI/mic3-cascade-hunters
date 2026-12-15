# Cascade Hunters — Teaching AI to Read Magic-Angle Graphene (MIC Hackathon 3, Challenge 2.3)

Physics-informed cascade feature extraction, Bayesian forward-model inverse inference, stress-tested uncertainty calibration, strictly blind real-STM exploration with joint Wong–Oh hypothesis testing, residual diagnostics, and 8 targeted off-grid `tbg-ipt` simulations.

## Headline Results

| Task | Metric | Baseline | Feature-ML (Model B) | Forward-Model Bayesian Inverse (Model A) |
|---|---|---:|---:|---:|
| **Task 2 (Held-out `dev`, $n=60$)** | Weighted near-hit rate | `0.833` | `0.983` | **`1.000`** (`60/60` exact, `1.00` 2σ cov) |
| **Task 2 (Synthetic, $n=240$)** | Weighted near-hit rate | `0.856` | `0.979` | **`1.000`** (`240/240` exact after neighbor fix) |
| **Task 2 (Stress-test Off-Grid, $n=16$)** | Near-hit / 2σ coverage | — | — | **`0.94` near / `0.94` 2σ cov** (`100%` non-floor σ) |
| **Task 2 (`test`, $n=240$)** | Submission & diagnostics | `0.842` (pub.) | `97.9%` near agreement w/ A | **`240/240` valid**, median `NLL2/NLL1 = 16–69×` (min `3.13×`) |

- **Task 1 (Theory vs. Experiment):** Quantified cascade features across all 86 DMFT+IPT cascades, 6 CT-QMC references (`cascade_plot_1..6`, `temperature_plot_1..3`), and 9 real spectral maps + $\mu(\nu)$ / compressibility datasets (`wong2020`, `oh2021`, `choi2021natphys`, `zhang2026`, `xiao2026`, `yu2022`). At $\varepsilon = 6, T = 11.6\text{ K}$, IPT overestimates branch/Hubbard energy scales by **1.84–1.96×** (`33.46 vs 18.21 meV`), shrinks pinned windows by **~44%**, and depins **0.10–0.12 $\nu$ earlier** than CT-QMC `cascade_plot_2`.
- **Task 3 (Blind Exploration, Joint Wong–Oh Test & Residual Diagnostics):**
  - Strictly blind fits never touch `twist_angle_deg`; post-fit unblinding confirms `wong2020/fig1c_low_res` at **`1.060°` MAP** (`1.052 ± 0.031°` vs authors' `1.06°`) and `oh2021/fig1c` at `1.080°` MAP (broad valley near upper grid edge vs authors' off-grid `1.13°`).
  - **Joint Wong–Oh Models A–D + 4-fold contiguous filling-block CV:** Both measurements share `w0/w1 = 0.7` with zero penalty (Model C `51.54` vs Model D `51.19` NLL/px); blur-sensitivity ablations confirm Wong (`ε=4, w=0.7`) and Oh (`ε=6, w=0.7`) are invariant across `σ_E ≤ 2.5, 4.5, 7.5 meV`, whereas Choi drifts (`ε=6 → 10`).
  - **Residual diagnostics (Fig. 6):** Opposite-sign zero-bias residual (`EF mean = −0.52 / −0.55 / −0.37` on real STM vs `+1.18` on CT-QMC) plus `12–46%` PH-antisymmetric variance (`+0.11` to `+0.13` best-side Pearson `r` gain on splitting `ν > 0` vs `ν < 0`).
  - **8 Off-grid `tbg-ipt` cascades (Fig. 5):** Filling the missing `ε = 5` node (`offgrid_th1.08_w0.7_eps5_T11.6`, `39/39` converged) beats **all 86 grid points** on Wong 2020 (`−2.1%` NLL, rank `#1/94`) and ranks `#4/94` on Oh 2021 (`+4.2%`), cutting the shared Model A Wong–Oh penalty from `+10.2%` down to `+4.2%`.

## Repository Layout

- `src/mic3/qmc.py` — Unified CT-QMC cascade & temperature loaders (`cascade_plot_1..6`, `temperature_plot_1..3`)
- `src/mic3/features.py` — Sub-pixel ridge tracking, pinned windows, resets, branch energies, Hubbard splittings, PH asymmetry, and $\mu(\nu)$ / $d\mu/dn$ features
- `src/mic3/forward_fast.py` — Numba-accelerated STM forward operator (`< 2e-15` exact match to `cascade_hunters.forward.make_pseudo`), closed-form smooth bias background $\tau(V)$, setpoint & glitch weighting, Huberized heteroscedastic NLL
- `src/mic3/inverse.py` — 4-stage Bayesian Forward-Model Profile-Likelihood Inverse Solver (`CascadeInverseSolver`)
- `src/mic3/feature_model.py` — Independent synthetic-trained invariant-feature ML ablation (`SyntheticFeatureMLModel`)
- `src/mic3/blind_fit.py` — Strictly blind real-experiment fitter (programmatically isolated from `twist_angle_deg`)
- `scripts/task1_compare.py` — Task 1 comparison pipeline (`results/task1/`)
- `scripts/task2_benchmark.py`, `scripts/task2_ablation_ml.py`, `scripts/task2_stress_test.py` — Synthetic calibration, held-out `dev` eval, 3-way ablation, stress-test calibration curve, and `submissions/submission.csv`
- `scripts/task3_explore.py`, `scripts/task3_physical_analysis.py`, `scripts/task3_joint_wong_oh.py`, `scripts/task3_residuals_and_identifiability.py` — Strictly blind real-STM fits, CT-QMC bias calibration, joint Wong–Oh Models A–D + contiguous CV, blur ablation, residual decomposition, and 3-slice identifiability (`results/task3/`)
- `scripts/run_offgrid_ipt.py` & `scripts/evaluate_offgrid.py` — Off-grid `tbg-ipt` sweep driver, convergence sensitivity check, and 94-cascade evaluation (`results/offgrid/`)
- `scripts/generate_figures.py` — Publication figures (`results/figures/fig1..fig8.png`)
- `notebooks/reproduce.ipynb` — End-to-end reproducibility notebook
- `submissions/submission.csv` — Final 240-row test submission with calibrated uncertainties
- `REPORT.md` — Concise 2-page scientific report

## Quick Reproduction

```bash
export CASCADE_HUNTERS_DATA=./data/hf_cache

# 1. Unit & physics sanity tests
.venv/bin/pytest -q

# 2. Task 1: Theory (IPT & CT-QMC) vs. Experiment feature comparison
.venv/bin/python scripts/task1_compare.py

# 3. Task 2: Synthetic calibration, held-out dev eval, 3-way ablation, stress-test & test submission
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python scripts/task2_benchmark.py --mode all --workers 12
PYTHONPATH=. .venv/bin/python scripts/task2_ablation_ml.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python scripts/task2_stress_test.py
.venv/bin/python -m cascade_hunters.score submissions/dev_predictions.csv

# 4. Task 3: Blind real-STM fits, joint Wong-Oh CV, residuals, identifiability & off-grid evaluation
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python scripts/task3_explore.py --workers 10
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python scripts/task3_physical_analysis.py
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python scripts/task3_joint_wong_oh.py
.venv/bin/python scripts/task3_residuals_and_identifiability.py
.venv/bin/python scripts/evaluate_offgrid.py

# 5. Regenerate figures 1-4 (Figs 5-8 are produced by evaluate_offgrid, residuals_and_identifiability, stress_test)
.venv/bin/python scripts/generate_figures.py
```
