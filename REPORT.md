# Cascade Hunters: Teaching AI to Read Magic-Angle Graphene
**MIC Hackathon 3 — Challenge 2.3 Scientific Report**

> **30-Second Takeaway:** We invert the STM forward simulator to recover **60/60 exact hits (`1.000`, `1.00` 2σ coverage)** on the strictly held-out `dev` benchmark (vs. `0.833` baseline, `0.983` feature-ML) and **240/240** on independent synthetic data. Applying the same solver strictly blindly to real magic-angle graphene experiments—backed by **22 targeted off-grid `tbg-ipt` simulations (including an 18-point dense Wong–Oh mini-grid)**, **leak-free all-105-candidate contiguous-block CV**, **feature-driving masking ablations**, and **residual decomposition**—reveals two core scientific findings: (1) coarse dielectric grid spacing (`Δε = 2` on `w0/w1 = 0.7`) inflated the apparent Wong 2020–Oh 2021 discrepancy, and both landscapes converge onto a shared `(θ ≈ 1.08°, w0/w1 = 0.70, ε ∈ [5.0, 5.5])` basin; and (2) real STM maps exhibit an **opposite-sign zero-bias residual** relative to CT-QMC (`−0.52/−0.55` vs. `+1.18`), where a minimal 3-parameter zero-bias pseudogap + particle-hole (PH) strain correction **doubles zero-refit held-out correlation** on Wong (`0.18 → 0.45`) and Oh (`0.28 → 0.51`).

---

## 1. Unified Benchmark Summary

| Evaluation Suite | Scope / Ground Truth | Accuracy (Exact / Near) | Uncertainty Calibration | Key Metric / Diagnostic |
|---|---|---:|---|---|
| **Official `dev` (`n=60`, held-out)** | On-grid pseudo-exp., zero leakage | **`1.000` / `1.000`** *(Base `0.833`, ML `0.983`)* | `1.00` 2σ cov (`0%` non-floor σ) | `|Δθ| = 0.000°`, `|Δε| = 0.00`, `|Δw| = 0.000` |
| **Synthetic (`n=240`, seed `77777`)** | Independent on-grid, all profiles | **`1.000` / `1.000`** *(Base `0.856`, ML `0.979`)* | `1.00` 2σ cov (`α_eff = 18.0`) | Zero misses after self-healing neighbor search |
| **Leave-Node-Out (`n=48`, 6 nodes)** | True grid point withheld from bank | `0.000` / **`1.000`** | **68%→`0.71`, 90%→`1.00`, 95%→`1.00`** | `100%` non-floor σ; `|Δθ| = 0.020°` vs `σ = 0.024°` |
| **Unseen Off-Grid (`n=152`, 19 pts)** | 19 unseen `T=11.6 K` `(θ, ε, w)` pts | `0.000` / **`0.704`** | **95% cov: θ=`0.88`, w=`0.77`, ε=`0.64`** | `100%` non-floor σ; honest ε discretization gap |
| **Hidden `test` (`n=240`)** | Unlabeled (`submissions/submission.csv`) | `97.9%` near w/ ML; `88.8%` w/ Base | 239/240 at floor (`NLL2/NLL1 ≥ 3.13×`) | Median `NLL2/NLL1`: `69.2× / 29.1× / 16.4×` |
| **Real STM (`wong`, `oh`, `choi`, `zhang`)** | Blind spectra (unblinded post-fit) | Wong MAP `1.06°` (pub. `1.06°`) | Broad valleys on Oh & Choi | Warped `r = 0.33–0.65`; `+pseudogap` CV `r → 0.51` |

*Exact/Near follows `cascade_hunters.score` (`|Δθ| ≤ 0.02°`, `|Δε| ≤ 1`, `|Δw| ≤ 0.05`). Unseen off-grid & leave-node-out evaluate continuous credibility intervals at `50% / 68% / 90% / 95%` nominal levels (`results/task2/uncertainty_calibration_multilevel.json`).*

---

## 2. Task 1 — Theory (DMFT+IPT & CT-QMC) vs. Real Experiments (Hero Fig. 1)

![Hero 1 — Problem Overview & Pinning Hierarchy](results/figures/hero/hero1_problem_overview.png)

Using sub-pixel ridge tracking, continuous interpolated pinned-window boundaries, outward depinning offsets, branch excursions, integer Hubbard splittings $\Delta_H(k)$, PH symmetry $r$, and Hartree-subtracted $\mu(\nu) - V\nu$ (`src/mic3/features.py`, `src/mic3/qmc.py`), we compared all 86 DMFT+IPT cascades, 6 CT-QMC references (`cascade_plot_1..6`, `temperature_plot_1..3`), and 9 real spectral/compressibility datasets:

1. **Quantitative IPT vs. CT-QMC bias at the nominal THF reference (`cascade_plot_2`, $0\%$ strain, $11.6\text{ K}$):** Against our exact off-grid IPT match ($\theta = 1.05^\circ, \varepsilon = 6, w_0/w_1 = 0.8, 11.6\text{ K}$, `39/39` converged), IPT overestimates branch excursion ($33.46$ vs. $18.21\text{ meV}$, **1.84×**) and CNP Hubbard splitting ($54.20$ vs. $27.62\text{ meV}$, **1.96×**), shrinks inner pinned width by **44%** ($0.387$ vs. $0.693\,\nu$), and depins **$0.110\,\nu$ earlier**. Fitting our blind IPT solver to `cascade_plot_2` maps it to `th1.00_w0.9_xi10_eps8` (`mean ε = 8.19`, `r = 0.579`), indicating a local solver shift of $\Delta\varepsilon \approx +2.0\text{ to }+2.2$ and $\Delta\theta \approx -0.04^\circ$. *Scope caveat:* because this bias is calibrated at a single nominal THF reference configuration, we report raw IPT fits alongside local QMC context rather than applying a universal constant $\Delta\varepsilon$ shift across parameter space.
2. **Threshold-invariant pinning hierarchy & distinct feature-parameter correlations:** Sweeping the pinning definition from $2$ to $6\text{ meV}$ preserves **`CT-QMC (0.41–0.73) > IPT (0.29–0.46) >> Real STM (0.01–0.17)`** at every threshold (Hero Fig. 1, right). Across all 86 IPT cascades, $\varepsilon$ strongly correlates with energy scales ($r(|E_{\max}|, \varepsilon) = -0.952$, $r(\Delta_H(0), \varepsilon) = -0.939$), whereas $\theta$ ($r = -0.635$) and $w_0/w_1$ ($r = +0.644$) correlate with depinning offset independently of $\varepsilon$ ($r = -0.001$). Real STM maps strongly break PH symmetry (PH $r = 0.21\text{--}0.83$ vs. `0.999` in symmetric theory), and Hartree-subtracted IPT $\mu(\nu)$ spans (`28.4–60.4 meV`) align with `zhang2026` (`25.0–27.8 meV`) while IPT's sawtooth RMS remains `2–4×` larger (`5.0–9.8` vs. `1.7–3.3 meV`).

---

## 3. Task 2 — Bayesian Forward-Model Inverse Solver & Multi-Level Calibration (Hero Fig. 2)

![Hero 2 — Task 2 Performance & Multi-Level Off-Grid Calibration](results/figures/hero/hero2_task2_performance_calibration.png)

Baseline correlation (`0.833` dev) fails on `miscalibrated` and `mixed` profiles whenever gate/bias axes warp ($V_{\text{cnp}}, dV/\nu, c_{\text{nl}}, dE_0, \gamma_{\text{tip}}$). Our Numba-accelerated 4-stage Bayesian inverse solver (`src/mic3/forward_fast.py`, `src/mic3/inverse.py`) reproduces `cascade_hunters.forward.make_pseudo` to **`< 2e-15` rel. $L_2$**, analytically cancels column jitter and tip glitches via $I(V_{\text{set}}, V_g) / I_{\text{set}}$, profiles smooth bias background $\tau(V) = \exp(b_1 u + b_2 u^2)$ inside a Huberized heteroscedastic NLL, and combines coarse PH-symmetry initialization, 8-parameter Powell optimization with self-healing neighbor expansion, and exact 7-point Gauss-Hermite refinement. Noise-scale-marginalized posteriors $P(c \mid D) \propto (\text{NLL}_c / \text{NLL}_{\min})^{-\alpha_{\text{eff}}/2}$ ($\alpha_{\text{eff}} = 18$) were calibrated strictly on independent synthetic data (`n=240`, seed `77777`, zero `dev` leakage).

- **Paired ablation & test diagnostics:** Model A achieves **`1.000` (`60/60` exact)** on strictly held-out `dev` vs. **`0.983`** for our synthetic-trained Feature-ML ablation (`Model B`, 1,500 cascades) and **`0.833`** for Baseline. On `test` (`submissions/submission.csv`), all 240 rows pass validation with strong separation (`min NLL2/NLL1 = 3.13×`, medians `69.2× / 29.1× / 16.4×`).
- **Honest multi-level uncertainty calibration (Hero Fig. 2, middle):** On on-grid `test`, 239/240 items sit at the configured floors (`θ_σ = 0.004°`, `ε_σ = 0.15`, `w_σ = 0.01`) because grid separation is sharp. To stress-test calibration where mistakes occur, we evaluated **200 unseen maps** (`results/task2/uncertainty_calibration_multilevel.json`):
  - **Leave-Node-Out (`n=48`, 6 interior nodes withheld):** `100%` non-floor σ, `100%` near-hit, simultaneous 3-parameter coverage **`0.71`** (68% nom.), **`1.00`** (90%), **`1.00`** (95%).
  - **Unseen Off-Grid (`n=152`, 19 unseen `T=11.6 K` points):** `100%` non-floor σ; `θ` is well matched (`|Δθ| = 0.0197°` vs. `mean θ_σ = 0.0200°`; **`88%`** at 95% nominal) and `w0/w1` reaches `77%`, while `ε` is mildly under-dispersed (**`64%`** at 95% nominal, `|Δε| = 0.467` vs. `σ = 0.346`, simultaneous all-3 `48%`) because discrete-grid posterior variance alone underestimates continuous off-grid discretization error across coarse `Δε = 2` gaps.

---

## 4. Task 3 — Blind Real-STM Discovery: Shared Wong–Oh Basin & Missing Physics (Hero Figs. 3–4)

![Hero 3 — Dense 18-Point Wong–Oh Landscape, Leak-Free CV & Feature Drivers](results/figures/hero/hero3_wong_oh_dense_landscape_cv.png)

All real-STM fits (`src/mic3/blind_fit.py`) are programmatically isolated from `meta.json["twist_angle_deg"]`. Post-fit unblinding yields `wong2020/fig1c_low` at **`1.06°` MAP** (`1.052 ± 0.031°` vs. authors' `1.06°`, `ε=4, w=0.7`, `r=0.449`), `oh2021/fig1c` at `1.08°` MAP (broad valley vs. off-grid `1.13°`, `ε=6, w=0.7`, `r=0.464`), and `choi2021/fig4a` at `1.02°` MAP (`ε=8, w=0.7`, `r=0.646`). Tight-calibration recomputation confirms true warped correlations (`0.374` Wong, `0.425` Oh, `0.498` Choi), and blur-ceiling ablations (`σ_E ≤ 2.5, 4.5, 7.5 meV`) show Wong (`ε=4, w=0.7`) and Oh (`ε=6, w=0.7`) are invariant across blur ceilings while Choi drifts (`ε=6 → 10`).

### 4.1 Targeted 18-Point Off-Grid Mini-Grid & Leak-Free All-105-Candidate Contiguous CV (Hero Fig. 3)
To test whether coarse dielectric sampling (`Δε = 2` on `w0/w1 = 0.7`, omitting odd `ε = 5`) caused the apparent Wong (`ε = 4`) vs. Oh (`ε = 6`) discrepancy on the same physical device, we computed a **complete 18-point off-grid `tbg-ipt` mini-grid** (`θ ∈ {1.04, 1.06, 1.08}°`, `ε ∈ {4.5, 5.0, 5.5}`, `w0/w1 ∈ {0.70, 0.75}`, `T = 11.6 K`, `36–39/39` converged fillings each) plus temperature sweeps and an explicitly separated post-unblinding `1.13°` diagnostic (`−9.2%` NLL on Oh along `w0/w1 = 0.8`, though `w0/w1 = 0.7` remains preferred):

1. **Both independent landscapes converge onto a shared `(θ ≈ 1.08°, w0/w1 = 0.70, ε ∈ [5.0, 5.5])` basin:** Across all **105 blind cascades**, `offgrid_th1.08_w0.7_eps5_T11.6` (`39/39` conv.) ranks **`#1/105` on Wong 2020 (`+0.0%`, beating all 86 grid points by `−2.1%`)** AND **`#4/105` on Oh 2021 (`+4.2%`)**, while `offgrid_th1.08_w0.7_eps5.5_T11.6` (`39/39` conv.) ranks **`#4/105` on Wong (`+4.6%`)** AND **`#2/105` on Oh (`+2.9%`)**. This halves the full-map shared Model A penalty (`+8.2% → +4.2%`).
2. **Leak-free all-105-candidate 4-fold contiguous-block CV (`results/task3/strict_cv_all_candidates.json`):** Evaluating *every* candidate in *every* fold on contiguous `~1.85 ν` held-out blocks with strictly zero held-out refitting confirms that the dense mini-grid improves **both Model A (`shape RMSE 0.782 → 0.779`, `shape r +0.026 → +0.041`, `frozen NLL/px 35.49 → 34.90`) and Model B (`0.776 → 0.773`)**. Yet **Model C (shared `w0/w1 = 0.70`, independent `ε, θ`) still achieves the best held-out generalization (`shape RMSE = 0.732`, `shape r = +0.152`, matching independent Model D `0.731`)**—showing that coarse `ε` spacing explains roughly half of the apparent Wong–Oh gap, while a modest residual difference (`ε_Wong ≈ 5.0` vs. `ε_Oh ≈ 5.5–6.0`) and unmodeled low-$T$/strain effects persist.
3. **Controlled feature-masking ablations (Hero Fig. 3, right):** Masking high-energy branches (`|V| > 25 mV`) pushes Wong `ε: 4 → 8` (`mean 5.1 → 8.6`) and Oh `ε: 6 → 9`, proving high-energy branches drive $\varepsilon$; masking integer resets (`|ν − k| ≤ 0.25`) collapses Oh, Choi, and CT-QMC onto `w0/w1 = 0.8`, proving resets distinguish $w_0/w_1$; masking `|V| ≤ 4 mV` pinning preserves `(ε, w0/w1)` while shifting $\theta$.

### 4.2 Why Synthetic Inversion Succeeds While Real Fits Remain Modest (`r ≈ 0.45–0.65`) (Hero Fig. 4)

![Hero 4 — Opposite-Sign Zero-Bias Residual & Out-of-Sample Pseudogap Validation](results/figures/hero/hero4_missing_physics_residuals_and_extensions.png)

Residual decomposition (`results/task3/residual_diagnostics.json`) reveals a striking **opposite-sign zero-bias residual**: on CT-QMC `cascade_plot_2`, `mean(Y − Ŷ)` within `|V| ≤ 4 mV` is **`+1.18`** (`9.11×` MSE concentration at `|V| ≤ 6 mV`, `1.5%` PH-antisymmetric) because symmetric CT-QMC has *stronger* Kondo pinning than IPT. Conversely, on **all three real STM maps**, `mean(Y − Ŷ)` at `|V| ≤ 4 mV` is **strongly negative** (`−0.52` Wong, `−0.55` Oh, `−0.37` Choi; `1.33×–2.94×` MSE concentration) alongside `12.4%–46.4%` PH-antisymmetric residual variance.

Testing minimal physically motivated extensions on **zero-refit 4-fold contiguous CV** (`results/task3/feature_ablations_and_extensions.json`) provides direct out-of-sample validation: adding 1 PH strain shift alone yields negligible gains (`Wong r: 0.181 → 0.222`, `Oh: 0.282 → 0.242`), whereas adding **2 constrained zero-bias pseudogap parameters (`α_gap, w_gap`) + 1 PH strain shift doubles zero-refit held-out correlation on Wong (`0.181 → 0.449`, RMSE `−15.2%`) and Oh (`0.282 → 0.507`, RMSE `−18.2%`, full-map `r → 0.684`)** and reduces Choi held-out RMSE (`0.501 → 0.470`). Missing zero-bias spectral suppression (pseudogap / K-IVC order / Coulomb blockade) and broken PH symmetry (heterostrain)—not optimizer failure—explain the gap between our `1.000` synthetic benchmark and real magic-angle graphene.
