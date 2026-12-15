"""Independent Model B: Synthetic-trained invariant spectral-feature ML classifier/regressor.

Provides an independent ML baseline trained strictly on synthetic forward-model
pseudo-experiments (`theory/ipt` + `cascade_hunters.forward`), for paired ablation
against the challenge `Baseline` (unwarped correlation) and our primary `CascadeInverseSolver`
(Bayesian forward-model profile-likelihood inversion).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import cascade_hunters as ch
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for


def extract_invariant_vector(didv: np.ndarray, bias: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """Extract axis-distortion-resistant spectral summary features from a cascade map.

    Features are invariant to multiplicative column jitter, tip glitches, and moderate
    gate/bias shifts:
    - Per-filling-quantile energy moments (ridge energy, mean |E|, spectral width, peak contrast)
    - Global bias marginal spectral profile (normalized quantiles)
    - Pinned fraction (|E_ridge| <= 4 mV) and reset-jump statistics
    - Energy autocorrelation / spectral sharpness statistics
    - Coarse 2D downsampled profile after column normalization and PH symmetrization
    """
    Y = np.clip(np.asarray(didv, dtype=np.float64), 0.0, None)
    bias = np.asarray(bias, dtype=np.float64)
    sel = np.abs(bias) <= 72.0
    Y = Y[sel, :]
    E = bias[sel]
    dE = abs(float(E[1] - E[0])) if len(E) > 1 else 0.8

    # Column-normalized + lightly smoothed map (cancels column jitter & multiplicative glitches)
    col_mean = Y.mean(axis=0, keepdims=True) + 1e-12
    Yn = Y / col_mean
    Ys = gaussian_filter1d(Yn, max(1.5 / dE, 0.5), axis=0)

    # Ridge energy & peak prominence per gate column
    idx_max = np.argmax(Ys, axis=0)
    ridge = E[idx_max]
    peak_val = np.max(Ys, axis=0)
    # Subtract median ridge to reduce global dE0 sensitivity
    ridge_c = ridge - float(np.median(ridge))

    # Distribution of |ridge|, ridge quantiles, peak contrast quantiles (axis-shift invariant!)
    q_grid = np.linspace(0.05, 0.95, 19)
    f_abs_ridge_q = np.quantile(np.abs(ridge_c), q_grid)
    f_ridge_q = np.quantile(ridge_c, q_grid)
    f_peak_q = np.quantile(peak_val, np.linspace(0.1, 0.9, 9))

    # Pinned fractions at multiple tolerances (invariant to linear gate stretch!)
    f_pin = np.array([
        np.mean(np.abs(ridge_c) <= tol) for tol in (2.5, 4.0, 6.0, 10.0, 16.0, 25.0)
    ])

    # Jump statistics along gate (reset magnitudes & count)
    dr = np.abs(np.diff(ridge))
    f_jumps = np.array([
        float(np.sum(dr > 8.0)),
        float(np.sum(dr > 14.0)),
        float(np.sum(dr > 22.0)),
        float(np.quantile(dr, 0.90)),
        float(np.quantile(dr, 0.95)),
        float(np.max(dr)) if len(dr) else 0.0,
    ])

    # Spectral moments per column (spectral weight spread & skewness in energy)
    w_norm = Ys / (Ys.sum(axis=0, keepdims=True) + 1e-12)
    e_mean = (E[:, None] * w_norm).sum(axis=0)
    e_var = (((E[:, None] - e_mean[None, :]) ** 2) * w_norm).sum(axis=0)
    e_std = np.sqrt(np.clip(e_var, 0.0, None))
    f_estd_q = np.quantile(e_std, np.linspace(0.1, 0.9, 9))

    # Global energy-axis marginal distribution (24 bins across [-70, 70] mV)
    marg_e = Ys.mean(axis=1)
    marg_e = marg_e / (marg_e.mean() + 1e-12)
    e_bins = np.linspace(-70.0, 70.0, 25)
    f_marg = np.array([
        float(marg_e[(E >= e_bins[k]) & (E < e_bins[k + 1])].mean())
        if np.any((E >= e_bins[k]) & (E < e_bins[k + 1])) else 0.0
        for k in range(24)
    ])

    # Coarse 2D grid (12 energy bins x 16 relative-gate bins) on PH-symmetrized map
    Y_ph = 0.5 * (Ys + Ys[::-1, ::-1])
    n_e, n_g = Y_ph.shape
    e_idx = np.linspace(0, n_e, 13, dtype=int)
    g_idx = np.linspace(0, n_g, 17, dtype=int)
    coarse_2d = np.zeros((12, 16), dtype=np.float64)
    for i in range(12):
        for j in range(16):
            patch = Y_ph[e_idx[i]:max(e_idx[i] + 1, e_idx[i + 1]),
                         g_idx[j]:max(g_idx[j] + 1, g_idx[j + 1])]
            coarse_2d[i, j] = float(patch.mean())
    f_2d = coarse_2d.ravel()

    return np.concatenate([
        f_abs_ridge_q, f_ridge_q, f_peak_q, f_pin, f_jumps, f_estd_q, f_marg, f_2d,
    ])


class SyntheticFeatureMLModel:
    """HistGradientBoosting ensemble trained purely on synthetic forward-model data."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.idx = ch.theory_index()
        self.w_classes = sorted({r["w0w1"] for r in self.idx})
        self.reg_theta = HistGradientBoostingRegressor(
            max_iter=250, max_depth=6, learning_rate=0.06, random_state=random_state,
        )
        self.reg_eps = HistGradientBoostingRegressor(
            max_iter=250, max_depth=6, learning_rate=0.06, random_state=random_state + 1,
        )
        self.clf_w0w1 = HistGradientBoostingClassifier(
            max_iter=250, max_depth=6, learning_rate=0.06, random_state=random_state + 2,
        )

    def fit_synthetic(self, n_samples: int = 1200, seed: int = 55555) -> None:
        rng = np.random.default_rng(seed)
        cache = {r["name"]: ch.load_theory(r["name"], mirror=True) for r in self.idx}
        X_list, y_t, y_e, y_w = [], [], [], []
        levels = list(LEVELS.items())
        profs = list(PROFILES.keys())

        for k in range(n_samples):
            row = self.idx[int(rng.integers(len(self.idx)))]
            lev, scale = levels[k % len(levels)]
            prof = profs[(k // len(levels)) % len(profs)]
            r = np.random.default_rng(int(rng.integers(2**31)))
            p = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
            pe = make_pseudo(cache[row["name"]], p, Grid.like("wong2020-low"), r, max_nu_gap=0.151, noise=True)
            X_list.append(extract_invariant_vector(pe["didv"], pe["bias"], pe["gate"]))
            y_t.append(row["theta"])
            y_e.append(row["eps"])
            y_w.append(self.w_classes.index(row["w0w1"]))

        X = np.vstack(X_list)
        self.reg_theta.fit(X, np.array(y_t))
        self.reg_eps.fit(X, np.array(y_e))
        self.clf_w0w1.fit(X, np.array(y_w))

    def predict(self, didv: np.ndarray, bias: np.ndarray, gate: np.ndarray) -> dict[str, float]:
        x = extract_invariant_vector(didv, bias, gate)[None, :]
        t_hat = float(self.reg_theta.predict(x)[0])
        e_hat = float(self.reg_eps.predict(x)[0])
        w_probs = self.clf_w0w1.predict_proba(x)[0]
        w_hat = float(self.w_classes[int(np.argmax(w_probs))])

        # Snap to nearest valid grid node for that w0w1
        cands = [r for r in self.idx if abs(r["w0w1"] - w_hat) < 1e-6]
        best = min(cands, key=lambda r: ((r["theta"] - t_hat) / 0.02) ** 2 + ((r["eps"] - e_hat) / 1.0) ** 2)
        return {
            "theta": float(best["theta"]),
            "eps": float(best["eps"]),
            "w0w1": float(best["w0w1"]),
            "theta_raw": t_hat,
            "eps_raw": e_hat,
        }
