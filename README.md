# Cascade Hunters — Teaching AI to Read Magic-Angle Graphene (MIC Hackathon 3, Challenge 2.3)

Physics-informed feature extraction, Bayesian forward-model inverse inference, strictly blind real-STM exploration, and targeted off-grid `tbg-ipt` simulations for twisted bilayer graphene (MATBG) cascades.

## Headline Results

| Task | Metric | Baseline | Feature-ML (Model B) | Forward-Model Bayesian Inverse (Model A) |
|---|---|---:|---:|---:|
| **Task 2 (Held-out `dev`, $n=60$)** | Weighted near-hit rate | `0.833` | `0.983` | **`1.000`** (`60/60` exact, `1.00` 2σ cov) |
| **Task 2 (Synthetic, $n=240$)** | Weighted near-hit rate | `0.856` | `0.979` | **`1.000`** (`240/240` exact after neighbor fix) |
| **Task 2 (`test`, $n=240$)** | Submission & diagnostics | `0.842` (pub.) | `97.9%` near agreement w/ A | **`240/240` valid**, median `NLL2/NLL1 = 16–69×` (min `3.13×`) |

- **Task 1 (Theory vs. Experiment):** Quantified cascade features across all 86 DMFT+IPT cascades, 6 CT-QMC references (`cascade_plot_1..6` + `temperature_plot_1..3`), and 9 real STM/planar/QTM maps + chemical potential/compressibility datasets (`wong2020`, `oh2021`, `choi2021natphys`, `zhang2026`, `xiao2026`, `yu2022`). At $\varepsilon = 6$, IPT overestimates branch/Hubbard energy scales by **1.84–1.95×** (`32.7–33.6 meV` vs `18.21 meV`), shrinks pinned windows by **0.30–0.38 $\nu$ (~44%)**, and depins **0.10–0.12 $\nu$ earlier** than CT-QMC (`cascade_plot_2`). Across the 86-point IPT grid, $\varepsilon$ controls energy scales ($r = -0.952$) while $\theta$ ($r = -0.635$) and $w_0/w_1$ ($r = +0.644$) control depinning offsets orthogonally to $\varepsilon$ ($r = -0.001$).
- **Task 3 (Strictly Blind Exploration & Off-Grid `tbg-ipt`):** Blind fits never read `twist_angle_deg`; post-fit unblinding confirms `wong2020/fig1c_low_res` at **`1.060°` MAP** (`1.052 ± 0.031°` vs authors' `1.06°`), `oh2021/fig1c` at `1.080°` MAP (pushing toward its off-grid `1.13°`), and monotonic electrostatic screening (`ε_Wong ≈ 4–5 < ε_Oh ≈ 6 < ε_Choi ≈ 7–8`, matching the 7.4× thinner hBN gate in Choi 2021). Splitting electron ($\nu > 0$) and hole ($\nu < 0$) sides raises best-side warped Pearson correlation by **+0.11 to +0.13** on every real STM map, quantifying broken particle-hole symmetry. Four targeted off-grid `tbg-ipt` cascades (including exact CT-QMC points at $\theta = 1.05^\circ, \varepsilon = 6, w_0/w_1 = 0.8$ at $T = 11.6$ K & $46.4$ K, plus off-grid $\theta = 1.06^\circ, \varepsilon = 5, w_0/w_1 \in \{0.7, 0.75\}$ at $T = 6.0$ K & $11.6$ K) test whether finer parameters and temperature close the theory–experiment gap.

## Repository Layout

- `src/mic3/qmc.py` — Unified CT-QMC cascade & temperature loaders (`cascade_plot_1..6`, `temperature_plot_1..3`)
- `src/mic3/features.py` — Sub-pixel ridge tracking, pinned windows, depinning/repinning resets, branch energies, Hubbard splittings, particle-hole asymmetry, and $\mu(\nu)$ / $d\mu/dn$ features
- `src/mic3/forward_fast.py` — Numba-accelerated STM forward operator (`< 2e-15` exact match to `cascade_hunters.forward.make_pseudo`), closed-form smooth bias background $\tau(V)$, setpoint & glitch weighting, Huberized heteroscedastic NLL
- `src/mic3/inverse.py` — 4-stage Bayesian Forward-Model Profile-Likelihood Inverse Solver (`CascadeInverseSolver`)
- `src/mic3/feature_model.py` — Independent synthetic-trained invariant-feature ML ablation (`SyntheticFeatureMLModel`)
- `src/mic3/blind_fit.py` — Strictly blind real-experiment fitter (programmatically isolated from `twist_angle_deg`)
- `scripts/task1_compare.py` — Task 1 comparison pipeline (`results/task1/`)
- `scripts/task2_benchmark.py` & `scripts/task2_ablation_ml.py` — Synthetic calibration, held-out `dev` eval, 3-way ablation, and `submissions/submission.csv`
- `scripts/task3_explore.py` & `scripts/task3_physical_analysis.py` — Strictly blind real-STM fits, CT-QMC solver-bias calibration, feature attribution, and post-fit unblinding (`results/task3/`)
- `scripts/run_offgrid_ipt.py` & `scripts/evaluate_offgrid.py` — Off-grid `tbg-ipt` sweep driver and evaluation (`results/offgrid/`)
- `scripts/generate_figures.py` — Publication figures (`results/figures/fig1..fig5.png`)
- `notebooks/reproduce.ipynb` — End-to-end reproducibility notebook
- `submissions/submission.csv` — Final 240-row test submission with calibrated uncertainties
- `REPORT.md` — Concise 2-page scientific report

## Quick Reproduction

```bash
export CASCADE_HUNTERS_DATA=./data/hf_cache

# 1. Run unit & physics sanity tests
.venv/bin/pytest -q

# 2. Task 1: Theory (IPT & CT-QMC) vs. Experiment feature comparison
.venv/bin/python scripts/task1_compare.py

# 3. Task 2: Synthetic calibration, held-out dev eval, and test submission
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python scripts/task2_benchmark.py --mode all --workers 12
PYTHONPATH=. .venv/bin/python scripts/task2_ablation_ml.py
.venv/bin/python -m cascade_hunters.score submissions/dev_predictions.csv

# 4. Task 3: Blind real-experiment fits, QMC bias calibration, and off-grid evaluation
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python scripts/task3_explore.py --workers 10
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python scripts/task3_physical_analysis.py
.venv/bin/python scripts/evaluate_offgrid.py

# 5. Regenerate all figures
.venv/bin/python scripts/generate_figures.py
```
