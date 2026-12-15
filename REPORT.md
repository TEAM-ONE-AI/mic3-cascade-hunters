# Cascade Hunters: Teaching AI to Read Magic-Angle Graphene
**MIC Hackathon 3 — Challenge 2.3 Scientific Report**

## Executive Summary
We present an end-to-end physics-grounded framework for comparing, identifying, and interpreting magic-angle twisted bilayer graphene (MATBG) spectroscopic cascades across DMFT+IPT theory, CT-QMC references, distorted STM pseudo-experiments, and real experimental datasets. Our Bayesian forward-model inverse solver achieves a **1.000 weighted near-hit rate (60/60 exact hits, 1.00 2σ coverage)** on the strictly held-out `dev` benchmark (vs. **0.833** baseline and **0.983** synthetic-trained feature-ML ablation), maintains **0.94 empirical 2σ coverage** on off-grid synthetic stress tests where exact grid hits are impossible, and produces 240 validated, uncertainty-calibrated test predictions in `submissions/submission.csv`. Applying the same solver strictly blindly to real STM datasets and CT-QMC references reveals **why the simulator succeeds on synthetic data yet achieves modest correlations (`r ≈ 0.45–0.65`) on nature**—quantifying IPT solver bias, testing the shared-device Wong–Oh hypothesis via contiguous-block cross-validation, decomposing experimental residuals, and demonstrating with 8 targeted off-grid `tbg-ipt` simulations that filling the missing `ε = 5` node (`th1.08_w0.7_eps5_T11.6`, 39/39 converged) outperforms all 86 grid points on Wong 2020 (`−2.1%` NLL) and reduces the shared Wong–Oh Model A penalty from `+10.2%` to `+4.2%`.

---

## 1. Task 1 — Theory vs. Experiment Feature Comparison
Using sub-pixel ridge tracking, continuous interpolated pinned-window boundaries, outward depinning/repinning offsets, branch excursions, integer Hubbard splittings $\Delta_H(k)$, particle-hole (PH) asymmetry, and Hartree-subtracted chemical potential $\mu(\nu) - V\nu$ (`src/mic3/features.py`, `src/mic3/qmc.py`), we benchmarked all 86 IPT cascades, 6 CT-QMC references (`cascade_plot_1..6`, `temperature_plot_1..3`), and 9 real spectral maps plus compressibility datasets (`wong2020`, `oh2021`, `choi2021natphys`, `zhang2026`, `xiao2026`, `yu2022`).

### 1.1 Quantitative IPT vs. CT-QMC Solver Bias & Experimental Features
Comparing CT-QMC `cascade_plot_2` (THF, 0% strain, $T = 11.6\text{ K}$, symmetric) directly against IPT grid nodes and our exact off-grid THF reference point ($\theta = 1.05^\circ, \varepsilon = 6, w_0/w_1 = 0.8, T = 11.6\text{ K}$):

| Model ($T = 11.6\text{ K}$, symm. unless noted) | Pinned frac. | Inner pin width ($\nu$) | Depin offset $\delta\nu$ | Branch $|E_{\max}|$ (meV) | $\Delta_H(0)$ (meV) | PH $r$ |
|---|---:|---:|---:|---:|---:|---:|
| **CT-QMC `cascade_plot_2`** | `0.648` | `0.693` | `-0.079` | `18.21` | `27.62` | `0.999` |
| **IPT off-grid `1.05°, ε=6, w=0.8`**\* | `0.408` (`-37%`) | `0.387` (`-44%`) | `-0.188` (`-0.110`) | `33.46` (`1.84×`) | `54.20` (`1.96×`) | `1.000` |
| **IPT grid `1.06°, ε=6, w=0.8`** | `0.408` | `0.381` | `-0.202` | `33.60` (`1.85×`) | `53.87` (`1.95×`) | `1.000` |
| **IPT grid `1.06°, ε=10, w=0.8`** | `0.487` | `0.413` | `-0.203` | `22.44` (`1.23×`) | `32.76` (`1.19×`) | `1.000` |
| **CT-QMC `plot_3` (0.15% strain)** | `0.420` | `0.415` | `-0.147` | `17.59` | `30.57` | `0.615` |
| **CT-QMC `plot_5` (K-IVC, 5.8 K)** | `0.627` | `0.537` | `-0.079` | `19.19` | `10.84` | `0.994` |
| **Real STM: `wong2020/fig1c_low`** | `0.093` | `0.341` | `-0.190` | `25.99` | `45.74` | `0.485` |
| **Real STM: `oh2021/fig1c`** | `0.058` | `0.138` | `-0.509` | `30.09` | `50.05` | `0.827` |
| **Real STM: `choi2021/fig4a`** | `0.124` | `0.473` | `-0.354` | `21.35` | `32.03` | `0.207` |

*\*Off-grid IPT features extracted with STM-like $A_f + 0.1 A_c$ (with $A_f + A_c$: $|E_{\max}| = 33.22\text{ meV}$, $\Delta_H(0) = 53.81\text{ meV}$, inner pin width $= 0.390\,\nu$).*

**Key physical findings (Figs. 1–2):**
1. **Distinct feature-parameter correlations across the 86-cascade IPT grid:** Dielectric constant $\varepsilon$ strongly correlates with energy scales ($r(|E_{\max}|, \varepsilon) = -0.952$, $r(\Delta_H(0), \varepsilon) = -0.939$, $r(\mu_{\text{sawtooth}}, \varepsilon) = -0.896$), whereas twist angle $\theta$ ($r = -0.635$) and corrugation $w_0/w_1$ ($r = +0.644$) correlate with outward depinning offsets independently of $\varepsilon$ ($r(\delta\nu_{\text{depin}}, \varepsilon) = -0.001$).
2. **Where symmetric IPT diverges from real STM:** Real STM maps break PH symmetry strongly (PH $r = 0.21\text{--}0.83$, compared to `0.999` in symmetric QMC and `0.600–0.615` in strained `cascade_plot_3` / 8-band `cascade_plot_1`) and strongly suppress zero-bias pinning (`0.06–0.12` vs `0.41–0.65` in symmetric theory). Subtracting the uniform THF Hartree term $V\nu$ brings IPT's $\mu(\nu)$ span across the $\theta = 1.04\text{--}1.06^\circ, \varepsilon = 4\text{--}10$ reference slice (`28.4–60.4 meV`; full 86-grid `18.6–69.6 meV`) into direct agreement with `zhang2026/fig2c_mu` (`25.0–27.8 meV`) and `xiao2026/mu_1p13deg`, while IPT's sawtooth RMS (`5.0–9.8 meV`; full 86-grid `3.7–11.9 meV`) remains 2–4× larger than experiment (`1.7–3.3 meV`), mirroring IPT's ~1.85× energy-scale overestimate.

---

## 2. Task 2 — Bayesian Forward-Model Inverse Solver & Stress-Test Calibration
Baseline correlation (`0.833` dev, `0.842` test) succeeds on `noisy-tip` and `warm-broad` but fails on `miscalibrated` and `mixed` profiles whenever gate/bias axes are warped ($V_{\text{cnp}}, dV/\nu, c_{\text{nl}}, dE_0, \gamma_{\text{tip}}$).

We built a Numba-accelerated 4-stage Bayesian inverse solver (`src/mic3/forward_fast.py`, `src/mic3/inverse.py`):
- **Exact forward verification:** Matches `cascade_hunters.forward.make_pseudo` to machine precision (`< 2e-15` rel. $L_2$: `1.80e-15` in `tests/test_inverse.py`, `1.74e-15` on medium/mixed; `< 1%` for our pre-broadened multi-scale Gaussian bank).
- **Analytical nuisance profiling & glitch rejection:** Setpoint current $I(V_{\text{set}}, V_g) / I_{\text{set}}$ cancels multiplicative column jitter and tip glitches while assigning inverse-variance column weights; smooth bias background $\tau(V) = \exp(b_1 u + b_2 u^2)$ is profiled via damped Gauss-Newton inside a Huberized heteroscedastic NLL.
- **Multi-stage global-to-exact inference & calibration:** (1) PH-symmetry initialization + coarse smoothed alignment across all 86 cascades using 8 anchors; (2) continuous 8-parameter Powell optimization plus self-healing neighbor expansion around the Stage-2 winner; (3) exact discrete-$\nu$ + 7-point Gauss-Hermite refinement; (4) noise-scale-marginalized posterior $P(c \mid D) \propto (\text{NLL}_c / \text{NLL}_{\min})^{-\alpha_{\text{eff}}/2}$ with $\alpha_{\text{eff}} = 18$ calibrated strictly on independent synthetic data (`n=240`, seed `77777`, zero `dev` leakage).

### 2.1 Three-Way Paired Ablation & Unlabeled Test Diagnostics (Fig. 3)
| Model | Synth (`n=240`) Overall | Synth Hard Exact / Near | Held-out `dev` (`n=60`) Overall | `dev` Exact (E/M/H) | `dev` Near (E/M/H) | `dev` 2σ Cov |
|---|---:|---:|---:|---|---|---:|
| **Baseline** (unwarped corr.) | `0.856` | `0.61 / 0.75` | `0.833` | `0.90 / 0.55 / 0.70` | `0.95 / 0.75 / 0.85` | `-` |
| **Feature-ML (Model B)** (HGB, 1.5k synth) | `0.979` | `0.76 / 0.96` | `0.983` | `0.90 / 0.90 / 0.85` | `1.00 / 0.95 / 1.00` | `-` |
| **Forward Inverse (Model A, ours)** | **`1.000`** | **`1.00 / 1.00`**\* | **`1.000`** | **`1.00 / 1.00 / 1.00`** | **`1.00 / 1.00 / 1.00`** | **`1.00`** |

*\*239/240 exact before adding self-healing neighbor expansion; 240/240 exact (`syn_0208` verified) afterward.*

On the unlabeled 240-item `test` split (`submissions/submission.csv`), all 240 rows pass schema/grid validation with **median `NLL_2nd / NLL_1st` = 69.2× (easy), 29.1× (medium), and 16.4× (hard)** (minimum **3.13×**). Cross-checks against Baseline (`75.4%` exact / `88.8%` near agreement, consistent with Baseline's published `75.3%` / `88.7%` test means) and Feature-ML (`97.9%` near agreement) provide promising consistency evidence alongside our `1.000` held-out `dev` score.

### 2.2 Stress-Testing Beyond Official Hard Level & True Uncertainty Calibration (Fig. 8)
Because 239/240 on-grid `test` items have `NLL_2nd / NLL_1st >= 3.13×` (collapsing posterior σ to the configured floors `θ_σ = 0.004°`, `ε_σ = 0.15`), we stress-tested the **exact locked solver** across 6 escalating synthetic regimes (`scripts/task2_stress_test.py`, `n = 96`, seed `88888`):

| Stress-Test Regime (`n=16` each) | Exact | Near | Empirical 2σ Cov | Mean `|Δθ|` (deg) | Mean `θ_σ` (deg) | Non-floor σ Frac. |
|---|---:|---:|---:|---:|---:|---:|
| `1.0× Hard` (official mixed) | `1.00` | `1.00` | `1.00` | `0.0000` | `0.0040` | `0%` |
| `1.5× Hard` (extreme warp) | `1.00` | `1.00` | `1.00` | `0.0000` | `0.0053` | `50%` |
| `2.2× Hard + 25% missing cols` | `1.00` | `1.00` | `1.00` | `0.0000` | `0.0202` | `100%` |
| `3.5× Hard + 40% missing cols` | `0.94` | `0.94` | `1.00` | `0.0037` | `0.0401` | `100%` |
| `OOD Strain (±4.5 mV PH break)` | `0.94` | `1.00` | `1.00` | `0.0013` | `0.0201` | `100%` |
| **`Off-Grid Truth (1.05°, w=0.75)`** | **`0.00`** | **`0.94`** | **`0.94`** | **`0.0163`** | **`0.0103`** | **`100%`** |

When exact grid recovery is impossible (`Off-Grid Truth`), 100% of posteriors automatically widen off the floor (`2θ_σ = 0.0206°` vs `|Δθ| = 0.0163°`) and hit **0.94 empirical 2σ coverage** (vs. nominal `0.95`), confirming genuine uncertainty calibration.

---

## 3. Task 3 — Blind Real-STM Exploration, Joint Device Testing & Off-Grid `tbg-ipt`
All real-experiment fits (`src/mic3/blind_fit.py`, `scripts/task3_explore.py`) are programmatically isolated from `meta.json["twist_angle_deg"]`, loaded **only post-fit**.

### 3.1 CT-QMC Solver-Bias Calibration & Blind Real-STM Fits (Fig. 4)
Fitting our blind IPT solver to CT-QMC `cascade_plot_2` ($\theta \approx 1.05^\circ, \varepsilon \approx 6, w_0/w_1 \approx 0.8, 11.6\text{ K}$) places it at **`th1.00_w0.9_xi10_eps8`** (`mean θ = 1.014 ± 0.020°`, `mean ε = 8.19`, `w0/w1 = 0.90`, `r = 0.579`), while our exact off-grid IPT cascade at `(1.05°, 6.0, 0.8)` ranks `#79/94`. Raw IPT thus incurs a systematic solver bias of **$\Delta\varepsilon \approx +2.0\text{ to }+2.2$**, **$\Delta(w_0/w_1) \approx +0.1$**, and **$\Delta\theta \approx -0.04^\circ$** relative to CT-QMC; K-IVC order (`plot_5`) adds a further `Δε ≈ +2` shift (`ε = 8 → 10`).

| Real STM Panel | Authors' $\theta$ (post-fit) | Blind MAP ($\theta, \varepsilon, w_0/w_1$) | Blind Mean $\theta$ | Tight-Cal MAP (true `r`) | Warped `r` (full / e / h) |
|---|---:|---|---|---|---|
| `wong2020/fig1c_low_res` (AA, ~6 K) | `1.06°` | `1.06°, ε=4, w=0.7` | `1.052 ± 0.031°` | `1.08°, ε=4, w=0.7` (`0.374`) | `0.449 / 0.578 / 0.523` |
| `wong2020/fig1c_high_res` (AA, ~6 K) | `1.06°` | `1.04°, ε=4, w=0.7` | `1.057 ± 0.031°` | `1.08°, ε=4, w=0.7` (`0.505`) | `0.561` |
| `oh2021/fig1c` (AA, 0.25 K) | `1.13°` *(off-grid)* | `1.08°, ε=6, w=0.7` | `1.048 ± 0.034°` | `1.08°, ε=6, w=0.7` (`0.425`) | `0.464 / 0.588 / 0.590` |
| `choi2021natphys/fig4a` (AA, 0.4 K) | `1.06°` | `1.02°, ε=8, w=0.7` | `1.036 ± 0.030°` | `1.00°, ε=8, w=0.7` (`0.498`) | `0.646 / 0.605 / 0.757` |
| `zhang2026/fig1b` (planar, 0.3 K) | `1.06°` | `1.02°, ε=4, w=0.8` | `1.045 ± 0.034°` | — | `0.332` |

### 3.2 Joint Wong–Oh Hypothesis Testing (Models A–D + Contiguous-Block CV)
To test whether Wong 2020 (`fig1c_low_res`) and Oh 2021 (`fig1c`) admit a shared physical explanation, we compared four nested models (`scripts/task3_joint_wong_oh.py`) on full-map loss and 4-fold contiguous filling-block CV (holding out entire `~1.85 ν` contiguous sectors to prevent pixel-correlation leakage):

| Model | Shared Parameters | Full-Map (Wong / Oh ΔNLL) | 4-Fold Contiguous CV Val NLL/px (Wong / Oh / Joint) |
|---|---|---|---|
| **Model A** | `θ, ε, w0/w1` (all) | `th1.08_w0.7_eps6` (`+10.2% / 0.0%`) | `56.00 / 54.40 / 55.20` (`r = −0.042 / +0.070`) |
| **Model B** | `ε, w0/w1` (local `θ`) | `th1.08_w0.7_eps6` (`+10.2% / 0.0%`) | `55.58 / 54.40 / 54.99` (`r = −0.014 / +0.070`) |
| **Model C** | `w0/w1` only | `w0/w1 = 0.7` (`0.0% / 0.0%`) | **`49.69 / 53.38 / 51.54`** (`r = +0.106 / +0.121`) |
| **Model D** | None (independent) | `eps=4` / `eps=6` (`0.0% / 0.0%`) | `49.69 / 52.69 / 51.19` (`r = +0.106 / +0.122`) |

On the 86-point grid (where `w0/w1 = 0.7` omits odd `ε = 5`), both devices share `w0/w1 = 0.7` with zero penalty (Model C ≈ Model D to `0.7%`), whereas forcing a shared even `ε` (Models A/B) degrades contiguous-block CV NLL by `+6.7%`—a discrepancy partially resolved by our off-grid `ε = 5` simulation below.

### 3.3 Experimental Residual Decomposition, Identifiability & Blur Sensitivity (Figs. 6–7)
- **Where symmetric IPT fails on nature (Fig. 6):** Residual decomposition (`results/task3/residual_diagnostics.json`) exposes a striking **opposite-sign zero-bias residual**: on CT-QMC `cascade_plot_2`, `mean(Y − Ŷ)` at `|V| <= 4 mV` is **`+1.18`** (`9.11×` MSE concentration at `|V| <= 6 mV`, `1.5%` PH-antisymmetric), because symmetric CT-QMC has *stronger* Kondo pinning than IPT. Conversely, on **all three real STM maps**, `mean(Y − Ŷ)` at `|V| <= 4 mV` is **strongly negative** (`−0.52` Wong, `−0.55` Oh, `−0.37` Choi; `1.33×–2.94×` MSE concentration at `|V| <= 6 mV`) with **`12.4%–46.4%` PH-antisymmetric residual variance** (`+0.11` to `+0.13` best-side Pearson `r` gain when splitting `ν > 0` vs `ν < 0`). Thus replacing IPT with zero-strain symmetric CT-QMC alone cannot fix the real-STM zero-bias deficit; mechanisms that suppress $A(\omega = 0)$ and break PH symmetry (heterostrain, K-IVC/pseudogap order) are plausible leading hypotheses.
- **Identifiability & nuisance-blur ablation (Fig. 7):** Wong 2020 has a sharp minimum (`1/86` candidates within `5% ΔNLL`), whereas Oh 2021 (`7/86` spanning `θ = 1.00–1.10°`) and Choi 2021 (`14/86`) exhibit broad valleys. Testing strict (`σ_E ≤ 2.5 meV`), moderate (`4.5 meV`), and default (`7.5 meV`) blur ceilings proves that **Wong (`ε = 4, w = 0.7`) and Oh (`ε = 6, w = 0.7`) are invariant across all three ceilings**, whereas **Choi drifts (`ε = 6 → 10`) under heavy blur**—an important identifiability caveat alongside the plausible electrostatic screening ordering (`ε_Wong < ε_Oh < ε_Choi`, matching Choi's 7.4× thinner hBN gate).

### 3.4 Stretch Goal — 8 Targeted Off-Grid `tbg-ipt` Simulations & Convergence Check (Fig. 5)
We computed 7 blind off-grid `tbg-ipt` cascades plus 1 explicitly labeled post-unblinding linear-extrapolation diagnostic at Oh's published `1.13°` (`results/offgrid/`, `results/task3/offgrid_evaluation.json`):
1. **Off-grid `th1.08_w0.7_eps5_T11.6` (39/39 converged) beats ALL 86 grid points on Wong 2020 and bridges Wong–Oh:** Filling the missing odd-`ε` node on `w0/w1 = 0.7` achieves **rank `#1/94` on Wong 2020** (`−2.1%` NLL vs best 86-grid point `th1.06_w0.7_eps4`) AND **rank `#4/94` on Oh 2021** (`+4.2%` NLL), cutting the shared Model A Wong–Oh penalty by more than half (`+10.2% → +4.2%`, `joint_rel = 2.042`).
2. **Temperature sweeps & post-unblinding `1.13°`:** Raising $T$ (`11.6 K → 46.4 K` at `1.05°, ε=6, w=0.8`) melts Kondo pinning (`pin_w: 0.387 → 0.228 ν`), jumping rank `#14 → #8` on Wong and `#68 → #11` on Oh. Extending `θ` to `1.13°` (`postunblind_th1.13_w0.8_eps6_T11.6`, 38/39 conv.) improves Oh 2021 by `−9.2%` NLL along the `w0/w1 = 0.8` slice (`rank #68 → #18`), though `w0/w1 = 0.7` remains preferred.
3. **DMFT convergence sensitivity:** At `T = 6.0 K`, including vs. excluding non-converged fillings shifts Wong NLL by only `−0.79%` on `eps = 5` (`32/39` conv.), but by `−11.24%` on `eps = 4` (`30/39` conv.) where 9 pinned-window points fail to converge—confirming why fully converged (`39/39`) `T = 11.6 K` sweeps provide cleaner likelihood comparisons.

**Conclusion:** Filling the missing `ε = 5` node on `w0/w1 = 0.7` genuinely improves Wong 2020 (`−2.1%`) and reconciles most of the Wong–Oh grid gap (`+4.2%` joint penalty), yet none of the 8 off-grid parameter/temperature sweeps eliminates the substantial zero-bias negative residual (`EF mean ≈ −0.5`) or PH-antisymmetric residual (`12–46%`), pointing to broken PH symmetry, heterostrain, low-$T$ K-IVC order, and impurity-solver approximations as the primary remaining discrepancies between theory and experiment.
