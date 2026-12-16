# Cascade Hunters — 2-Minute Video Script & Slide Storyboard
**Target Duration:** `2:00` (`120 seconds`) | **Spoken Word Count:** `~295 words` (~147 words/min — calm, clear, punchy pace)  
**Format:** Human voiceover + 5 clean slides built directly from our 4 Hero Figures (`results/figures/hero/hero1..hero4.png`), compatible with Keynote/PowerPoint/Google Slides or Google Flow visual transitions.

---

## Slide-by-Slide Storyboard & Timed Narration

### Slide 1 — Hook & The Problem (`0:00 – 0:22`, ~52 words)
- **Visual:** Show **`hero1_problem_overview.png`** (full width; animate a left-to-right spotlight sweep across CT-QMC → DMFT+IPT → Warped Pseudo-Experiment → Real STM Wong 2020 → Pinning Hierarchy).
- **On-screen title:** *Cascade Hunters: Inverting the Simulator, Finding the Missing Physics*
- **Voiceover:**
  > "In magic-angle twisted bilayer graphene, localized flat-band $f$-electrons hybridize with dispersive Dirac $c$-electrons—the Song–Bernevig topological heavy fermion picture—creating spectroscopic cascades that pin at zero energy and reset at every integer filling. Reading microscopic parameters from scanning tunneling spectra requires crossing two gaps: instrument distortions in the simulator, and missing physics between simplified models and nature."

---

### Slide 2 — Task 1 & Task 2: Exact Forward Inversion (`0:22 – 0:50`, ~68 words)
- **Visual:** Show **`hero2_task2_performance_calibration.png`** (highlight Panel A bar chart first, then Panel B calibration curve, then Panel C test separation histogram).
- **On-screen callout badge:** **`1.000` Held-Out Dev (`60/60` exact) | `240/240` Synthetic | `100%` Non-Floor Unseen σ**
- **Voiceover:**
  > "Starting from a unified cascade feature space across theory and experiment, our synthetic-trained feature-ML model jumps from the 0.833 baseline to **0.983** on held-out dev. To reach **1.000**, we built a Numba-accelerated Bayesian forward-model inverse solver matching the STM simulator to machine precision, analytically cancelling tip glitches via the setpoint current and profiling smooth tunneling backgrounds. With zero leakage from dev, it recovers **60 out of 60 exact hits** on held-out dev and **240 out of 240** on synthetic data."
  > *(Pause 0.5s while pointing to Panel B)*
  > "To verify uncertainty where errors actually happen, we tested 200 unseen off-grid and withheld-node cascades: 100% of posteriors widen off the floor, hitting 100% 95%-coverage on withheld nodes while honestly exposing mild dielectric under-dispersion across coarse grid gaps."

---

### Slide 3 — Task 3 Discovery: Dense 18-Point Off-Grid Wong–Oh Basin (`0:50 – 1:25`, ~88 words)
- **Visual:** Show **`hero3_wong_oh_dense_landscape_cv.png`** (zoom briefly on the two side-by-side dense heatmaps in Panels A & B showing `offgrid_th1.08_w0.7_eps5` and `eps5.5` lighting up in bright yellow, then sweep across Panel C leak-free CV and Panel D masking ablation).
- **On-screen callout badge:** **18 New Off-Grid `tbg-ipt` Runs → Shared `(θ ≈ 1.08°, w0/w1 = 0.70, ε ≈ 5.0–5.5)` Basin**
- **Voiceover:**
  > "Then we ran the exact same solver strictly blindly on real STM experiments—never touching published twist angles until after fitting. On the standard 86-cascade grid, two measurements of the same device—Wong 2020 and Oh 2021—seemed to disagree on dielectric screening: epsilon 4 versus 6. But that grid skips odd epsilon on corrugation 0.7."
  > "So we computed a complete **18-point off-grid DMFT+IPT mini-grid** spanning epsilon 4.5 to 5.5. Both independent landscapes immediately converged onto a shared basin at `w0/w1 = 0.7` and `epsilon 5 to 5.5`—with our off-grid `epsilon = 5` cascade beating all 86 original grid points on Wong and halving the shared Wong–Oh penalty. Leak-free 4-fold contiguous cross-validation confirms this improves shared models, while masking ablations prove high-energy branches pin epsilon and integer resets identify corrugation."

---

### Slide 4 — Missing Physics in Nature: Opposite-Sign Residuals (`1:25 – 1:50`, ~62 words)
- **Visual:** Show **`hero4_missing_physics_residuals_and_extensions.png`** (focus on the dark blue zero-bias dip in Wong & Oh vs. the bright red Kondo ridge in CT-QMC, then highlight the green bars doubling held-out CV correlation on the right).
- **On-screen callout badge:** **Real STM `EF = −0.52 / −0.55` vs. CT-QMC `+1.18` | `+Pseudogap` Doubles Held-Out CV `r`**
- **Voiceover:**
  > "So why does our solver hit 1.000 on synthetic data yet only 0.45 to 0.65 correlation on real graphene? Residual maps prove that **even the most accurate zero-strain symmetric solver—CT-QMC—misses IPT in the opposite direction of nature**: CT-QMC shows a bright red zero-bias Kondo ridge (`+1.18`), whereas every real STM map shows a deep blue zero-bias deficit (`−0.52` to `−0.55`) plus strong particle-hole asymmetry. Adding just three constrained parameters—a zero-bias pseudogap and strain shift—**doubles zero-refit held-out correlation** on Wong and Oh."

---

### Slide 5 — Closing & Reproducibility (`1:50 – 2:00`, ~25 words)
- **Visual:** Clean summary card with 4 thumbnail icons (`hero1..hero4`), key headline numbers, and repo URL `github.com/edudc/mic3-cascade-hunters`.
- **On-screen text:**
  - `1.000` Held-Out Dev (`60/60`) | `240/240` Test Submitted (`submissions/submission.csv`)
  - `22` Off-Grid `tbg-ipt` Cascades + Leak-Free CV + Out-of-Sample Pseudogap Proof
  - Fully Reproducible: `pip install -e ".[dev]" && pytest`
- **Voiceover:**
  > "We recovered all 60 dev cascades, reconciled the shared Wong–Oh basin with targeted off-grid simulations, and pinpointed the missing zero-bias physics in nature. Everything is public and reproducible in our repository. Thank you."

---

## Optional Google Flow / Visual Motion Prompts (If Using AI Video Assembly)
If you assemble the video in Google Flow (or Keynote Magic Move) behind your voiceover:
1. **Intro (`0:00–0:22`):** Smooth horizontal pan over `hero1_problem_overview.png` from CT-QMC to Real STM, pausing 4 seconds on the pinning-hierarchy line chart (`QMC > IPT >> Real STM`).
2. **Task 2 (`0:22–0:50`):** Subtle zoom into `hero2_task2_performance_calibration.png` Panel A (`0.83 → 0.98 → 1.00`), then slide right across Panel B (calibration curves) and Panel C (test separation).
3. **Wong–Oh Discovery (`0:50–1:25`):** Zoom into `hero3_wong_oh_dense_landscape_cv.png` Panels A & B (highlight the bright yellow `+0.0%` and `+2.9% / +4.2%` cells at `θ=1.08°, ε=5.0–5.5`), then pull back to reveal Panels C & D.
4. **Missing Physics (`1:25–1:50`):** Zoom into `hero4_missing_physics_residuals_and_extensions.png` Panels 1–3 contrasting the blue zero-bias trenches (Wong/Oh) against the red ridge (CT-QMC), then pan right to the green bars jumping `0.18 → 0.45` and `0.28 → 0.51`.
5. **Outro (`1:50–2:00`):** Clean dark-navy closing card with the 4 Hero thumbnails and GitHub repository link.

## Recording Checklist (Before Recording Voiceover)
- [ ] Practice once with a stopwatch: aim for `1:55–2:00` total (~145–150 wpm; do not rush Slide 3!).
- [ ] Pronounce technical terms cleanly: "mu-of-nu" ($\mu(\nu)$), "epsilon" ($\varepsilon$), "w-zero over w-one" ($w_0/w_1$), "CT-QMC", "DMFT plus IPT".
- [ ] Keep cursor/laser highlight synchronized with the 3 key numbers: **1.000 dev**, **18-point off-grid epsilon 5–5.5 basin**, and **opposite-sign zero-bias pseudogap doubling held-out correlation**.
