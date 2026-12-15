# Scientific Specification — Challenge 2.3: Cascade Hunters (Magic-Angle Graphene)

- **Challenge ID & Title:** 2.3 — Cascade Hunters: Teaching AI to Read Magic-Angle Graphene (Constructor Labs, $1,500 Prize)
- **Repositories & Data:**
  - Official package & scoring: `data/vendor/cascade-hunters` (`https://github.com/omniscale-ai/cascade-hunters`)
  - Real-axis THF DMFT+IPT solver: `data/vendor/tbg-ipt` (`https://github.com/omniscale-ai/tbg-ipt`)
  - Dataset (~300 MB): `CASCADE_HUNTERS_DATA=./data/hf_cache` (`omniscale-ai/cascade-hunters`)
- **Tasks:**
  1. **Compare:** Extract cascade features (pinned windows, resets, branch energies) from real STM spectra & theory (`IPT` and `CT-QMC`). Quantify where theory matches vs fails.
  2. **Identify (Scored):** Predict `id, theta, eps, w0w1` (+ calibrated `theta_sigma, eps_sigma, w0w1_sigma`) on `test` (240 pseudo-experiments across `easy`, `medium`, `hard`). Primary metric (`cascade_hunters.score`): weighted near-hit rate (`weights: easy=1, medium=2, hard=3`; near-hit: `|dtheta| <= 0.02 deg`, `|deps| <= 1`, exact `w0w1`). Validate locally on `dev` (`60` labeled pseudo-experiments) without leakage!
  3. **Explore (Judged on scientific argument + blind fit):** Blindly fit `theta, eps, w0w1` on real experiments (`wong2020`, `oh2021`, etc.) from spectra alone; compare against `meta.json["twist_angle_deg"]` ONLY post-fit as an out-of-sample check; verify Wong 2020 & Oh 2021 consistency on the same device; account for known IPT bias vs CT-QMC (narrower pinned windows, earlier resets).
  4. **Stretch Goal (Compute Advantage on `labcl` 64-core / Arrhenius):** Compute off-grid `tbg-ipt` cascades (`theta`, `eps`, `w0/w1`, `--T`) to test whether finer/off-grid points close theory-experiment gaps.
- **Submission Format:**
  - `submissions/submission.csv` (`id,theta,eps,w0w1,theta_sigma,eps_sigma,w0w1_sigma`)
  - Clean reproducible public GitHub repo + 2-page report + ~2-min video.
