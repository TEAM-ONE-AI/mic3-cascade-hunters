"""Bayesian Forward-Model Inverse Solver for Magic-Angle Graphene Cascades.

Infers the underlying THF model parameters (theta, eps, w0w1) and calibrated
uncertainties (theta_sigma, eps_sigma, w0w1_sigma) from an STM dI/dV(V, V_g) map
(optionally accompanied by tunneling current I(V, V_g)) via 4 stages:

1. Coarse global axis screening across all 86 theory cascades using smoothed maps
   and multi-start alignment (nominal + particle-hole symmetry + global anchor grid)
   so even `hard` miscalibrated/mixed distortions enter the global basin.
2. Continuous 8-parameter profile-likelihood optimization (V_cnp, dV_per_nu, c_nl,
   dE0, gamma_tip, sigma_E, sigma_nu, r_cf) with analytical closed-form profiling
   over smooth bias background tau(V) and STM setpoint / per-column scaling.
3. Exact discrete-nu forward-model refinement (matching `_pseudoexp.py` nearest-nu
   + 7-point Gauss-Hermite quadrature + exact setpoint physics) on top candidates.
4. Scale-invariant Bayesian posterior P(c | D) marginalizing unknown noise variance,
   producing Bayes-optimal grid predictions and calibrated uncertainties.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .forward_fast import (
    COARSE_SIGMA_E,
    CascadeBank,
    CascadeEntry,
    _GH_W,
    _GH_X,
    fast_corr_score_nb,
    preprocess_observation,
    profile_nll_nb,
    render_from_table_nb,
    render_multiscale_nb,
)


@dataclass
class NuisanceConfig:
    """Physical bounds and Gaussian prior standard deviations for nuisance params."""

    v_cnp_nom: float = 0.0
    dv_nom: float = 9.5
    v_cnp_sd: float = 0.65
    dv_rel_sd: float = 0.04
    c_nl_sd: float = 0.065
    de0_sd: float = 0.65
    gamma_sd: float = 0.65
    sigma_e_max: float = 4.2
    sigma_nu_max: float = 0.085
    r_cf_max: float = 0.35
    b1_prior_sd: float = 0.45
    b2_prior_sd: float = 0.25
    sigma_w: float = 0.045
    sigma_f: float = 0.015
    huber_delta: float = 4.0
    prior_weight: float = 0.5  # Mild MAP regularization relative to ~14k pixels
    dv_rel_bound: float = 0.12
    v_cnp_bound: float = 2.2
    c_nl_bound: float = 0.20
    de0_bound: float = 2.2
    gamma_bound: float = 2.2
    use_setpoint_if_available: bool = True

    @classmethod
    def for_pseudo_level(cls, level: str | None) -> "NuisanceConfig":
        scales = {"easy": 0.5, "medium": 1.0, "hard": 2.0}
        s = scales.get(level or "", 1.5)
        return cls(
            v_cnp_nom=0.0,
            dv_nom=9.5,
            v_cnp_sd=max(0.5 * s * 1.3, 0.35),
            dv_rel_sd=max(0.03 * s * 1.3, 0.025),
            c_nl_sd=max(0.05 * s * 1.3, 0.035),
            de0_sd=max(0.5 * s * 1.3, 0.35),
            gamma_sd=max(0.5 * s * 1.3, 0.35),
            sigma_e_max=max(2.2 * s, 2.5),
            sigma_nu_max=min(0.035 * s + 0.015, 0.095),
            r_cf_max=0.35,
            b1_prior_sd=max(0.25 * s * 1.5, 0.30),
            b2_prior_sd=max(0.12 * s * 1.5, 0.15),
            sigma_w=max(0.035 * min(s, 1.5), 0.030),
            sigma_f=max(0.012 * min(s, 1.5), 0.012),
            huber_delta=4.0,
            prior_weight=1.0,
            dv_rel_bound=max(0.05 * s * 1.3 + 0.02, 0.08),
            v_cnp_bound=max(0.75 * s * 1.3 + 0.3, 1.2),
            c_nl_bound=max(0.075 * s * 1.3 + 0.03, 0.10),
            de0_bound=max(0.75 * s * 1.3 + 0.3, 1.2),
            gamma_bound=max(0.75 * s * 1.3 + 0.3, 1.2),
            use_setpoint_if_available=True,
        )

    @classmethod
    def for_experiment(
        cls,
        v_cnp_nom: float,
        dv_nom: float,
        dv_rel_bound: float = 0.20,
        v_cnp_nu_bound: float = 0.45,
        de0_bound: float = 8.0,
        gamma_bound: float = 3.0,
        sigma_e_max: float = 7.5,
        use_setpoint: bool = False,
    ) -> "NuisanceConfig":
        """Weakly informative physical priors for real STM experiments."""
        v_cnp_b = abs(dv_nom) * v_cnp_nu_bound
        return cls(
            v_cnp_nom=float(v_cnp_nom),
            dv_nom=float(dv_nom),
            v_cnp_sd=abs(dv_nom) * 0.25,
            dv_rel_sd=0.10,
            c_nl_sd=abs(dv_nom) * 0.025,
            de0_sd=3.0,
            gamma_sd=1.5,
            sigma_e_max=sigma_e_max,
            sigma_nu_max=0.14,
            r_cf_max=0.60,
            b1_prior_sd=0.90,
            b2_prior_sd=0.60,
            sigma_w=0.06,
            sigma_f=0.03,
            huber_delta=3.5,
            prior_weight=0.25,
            dv_rel_bound=dv_rel_bound,
            v_cnp_bound=v_cnp_b,
            c_nl_bound=abs(dv_nom) * 0.05,
            de0_bound=de0_bound,
            gamma_bound=gamma_bound,
            use_setpoint_if_available=use_setpoint,
        )


@dataclass
class PosteriorCalibration:
    """Calibration parameters fitted ONLY on independent synthetic validation data."""

    alpha_eff: float = 60.0       # Effective DOF in log-ratio posterior
    nll_eps: float = 1e-6         # Small floor for noiseless cases
    theta_floor: float = 0.002    # deg, minimum uncertainty floor
    eps_floor: float = 0.10       # dimensionless, minimum uncertainty floor
    w0w1_floor: float = 0.005     # dimensionless, minimum uncertainty floor
    use_bayes_near_decision: bool = False  # MAP vs Bayes near-hit decision


@dataclass
class CandidateFit:
    name: str
    theta: float
    eps: float
    w0w1: float
    coarse_corr: float
    stage2_nll: float
    final_nll: float
    params: dict[str, float]


@dataclass
class InverseResult:
    theta: float
    eps: float
    w0w1: float
    theta_sigma: float
    eps_sigma: float
    w0w1_sigma: float
    map_cascade: str
    posterior: dict[str, float]
    candidates: list[CandidateFit]
    best_params: dict[str, float]
    ph_init: tuple[float, float]


def estimate_ph_center(
    Y_norm_coarse: np.ndarray,
    bias: np.ndarray,
    gate: np.ndarray,
    v_cnp_nom: float,
    v_cnp_bound: float,
    de0_bound: float,
) -> tuple[float, float]:
    """Estimate initial (V_cnp, dE0) via particle-hole symmetry A(w, -nu) = A(-w, nu)."""
    # Subsample bias for speed
    b_step = max(1, len(bias) // 64)
    b_sub = bias[::b_step]
    Y_sub = Y_norm_coarse[::b_step, :]
    # Center-normalize Y_sub
    Y_c = Y_sub - Y_sub.mean()
    norm_y = float(np.linalg.norm(Y_c)) + 1e-12

    v_grid = np.linspace(v_cnp_nom - v_cnp_bound * 0.85, v_cnp_nom + v_cnp_bound * 0.85, 11)
    e_grid = np.linspace(-de0_bound * 0.85, de0_bound * 0.85, 9)

    best_score = -1e9
    best_pair = (v_cnp_nom, 0.0)
    g0, dg = float(gate[0]), float(gate[1] - gate[0]) if len(gate) > 1 else 1.0
    b0, db = float(b_sub[0]), float(b_sub[1] - b_sub[0]) if len(b_sub) > 1 else 1.0
    nb, ng = Y_sub.shape

    for vc in v_grid:
        g_mir = 2.0 * vc - gate
        jg = np.round((g_mir - g0) / dg).astype(int)
        valid_g = (jg >= 0) & (jg < ng)
        if valid_g.sum() < ng // 2:
            continue
        jg_v = jg[valid_g]
        idx_g = np.where(valid_g)[0]
        for de in e_grid:
            b_mir = 2.0 * de - b_sub
            ib = np.round((b_mir - b0) / db).astype(int)
            valid_b = (ib >= 0) & (ib < nb)
            if valid_b.sum() < nb // 2:
                continue
            ib_v = ib[valid_b]
            idx_b = np.where(valid_b)[0]
            a = Y_sub[np.ix_(idx_b, idx_g)]
            b = Y_sub[np.ix_(ib_v, jg_v)]
            ac = a - a.mean()
            bc = b - b.mean()
            sc = float(np.sum(ac * bc) / (np.linalg.norm(ac) * np.linalg.norm(bc) + 1e-12))
            if sc > best_score:
                best_score = sc
                best_pair = (float(vc), float(de))
    return best_pair


class CascadeInverseSolver:
    """Forward-model Bayesian inverse solver over the IPT cascade grid."""

    def __init__(
        self,
        bank: CascadeBank | None = None,
        calibration: PosteriorCalibration | None = None,
        k_stage2: int = 16,
        k_stage3: int = 10,
    ) -> None:
        self.bank = CascadeBank() if bank is None else bank
        self.calibration = PosteriorCalibration() if calibration is None else calibration
        self.k_stage2 = int(k_stage2)
        self.k_stage3 = int(k_stage3)

        # Representative anchor cascades spanning interaction strengths & parameter corners
        anchor_names = [
            "th1.06_xi10_eps4",
            "th1.06_xi10_eps6",
            "th1.06_xi10_eps8",
            "th1.06_xi10_eps10",
            "th1.02_w0.7_xi10_eps6",
            "th1.08_w0.7_xi10_eps4",
            "th1.06_w0.9_xi10_eps6",
            "th1.00_w0.9_xi10_eps10",
        ]
        self.anchors = [self.bank.by_name[n] for n in anchor_names if n in self.bank.by_name]
        if not self.anchors:
            self.anchors = self.bank.entries[: min(4, len(self.bank.entries))]

    def _nuisance_prior_penalty(self, x: np.ndarray, cfg: NuisanceConfig) -> float:
        v_cnp, dv, c_nl, de0, gamma, sig_e, sig_nu, r_cf = x
        dv_rel = (dv - cfg.dv_nom) / abs(cfg.dv_nom)
        pen = (
            ((v_cnp - cfg.v_cnp_nom) / cfg.v_cnp_sd) ** 2
            + (dv_rel / cfg.dv_rel_sd) ** 2
            + (c_nl / cfg.c_nl_sd) ** 2
            + (de0 / cfg.de0_sd) ** 2
            + (gamma / cfg.gamma_sd) ** 2
        )
        return 0.5 * cfg.prior_weight * pen

    def _coarse_axis_search(
        self,
        obs: dict,
        cfg: NuisanceConfig,
        ph_init: tuple[float, float],
    ) -> list[np.ndarray]:
        """Find top global 5-param axis basins (V_cnp, dV_per_nu, c_nl, dE0, gamma_tip)."""
        bias = obs["bias"]
        gate = obs["gate"]
        Y_nc = obs["Y_norm_coarse"]
        cw = obs["col_weights"]
        vc_ph, de_ph = ph_init

        # Structured coarse grid over (dV_per_nu, gamma_tip, c_nl) around nominal & PH center
        dv_mults = np.linspace(1.0 - 0.85 * cfg.dv_rel_bound, 1.0 + 0.85 * cfg.dv_rel_bound, 7)
        gammas = np.linspace(-0.75 * cfg.gamma_bound, 0.75 * cfg.gamma_bound, 5)
        cnls = np.linspace(-0.65 * cfg.c_nl_bound, 0.65 * cfg.c_nl_bound, 3)

        best_global = (-1e9, np.array([cfg.v_cnp_nom, cfg.dv_nom, 0.0, 0.0, 0.0]), self.anchors[0])
        # First pass: vary dV and gamma at PH center across diverse anchors
        for ent in self.anchors:
            for dm in dv_mults:
                dv = cfg.dv_nom * dm
                for gm in gammas:
                    L = render_from_table_nb(
                        ent.Af_coarse, ent.Ac_coarse, ent.tnu, ent.w0, ent.dw,
                        bias, gate, vc_ph, dv, 0.0, de_ph, gm, 0.05, 0.12,
                        _GH_X, _GH_W, True,
                    )
                    sc = fast_corr_score_nb(Y_nc, L, cw)
                    if sc > best_global[0]:
                        best_global = (sc, np.array([vc_ph, dv, 0.0, de_ph, gm]), ent)

        # Refine c_nl, v_cnp, de0 around best_global on that anchor
        _, x_seed, best_ent = best_global
        best_sc = best_global[0]
        vc_grid = np.linspace(
            max(cfg.v_cnp_nom - cfg.v_cnp_bound, x_seed[0] - 0.5 * cfg.v_cnp_bound),
            min(cfg.v_cnp_nom + cfg.v_cnp_bound, x_seed[0] + 0.5 * cfg.v_cnp_bound),
            5,
        )
        for cnl in cnls:
            for vc in vc_grid:
                L = render_from_table_nb(
                    best_ent.Af_coarse, best_ent.Ac_coarse, best_ent.tnu, best_ent.w0, best_ent.dw,
                    bias, gate, vc, x_seed[1], cnl, x_seed[3], x_seed[4], 0.05, 0.12,
                    _GH_X, _GH_W, True,
                )
                sc = fast_corr_score_nb(Y_nc, L, cw)
                if sc > best_sc:
                    best_sc = sc
                    x_seed = np.array([vc, x_seed[1], cnl, x_seed[3], x_seed[4]])

        # Quick local Powell polish of the 5 axis params on the best anchor
        bounds5 = [
            (cfg.v_cnp_nom - cfg.v_cnp_bound, cfg.v_cnp_nom + cfg.v_cnp_bound),
            (cfg.dv_nom * (1.0 - cfg.dv_rel_bound), cfg.dv_nom * (1.0 + cfg.dv_rel_bound)),
            (-cfg.c_nl_bound, cfg.c_nl_bound),
            (-cfg.de0_bound, cfg.de0_bound),
            (-cfg.gamma_bound, cfg.gamma_bound),
        ]

        def obj5(z: np.ndarray) -> float:
            L = render_from_table_nb(
                best_ent.Af_coarse, best_ent.Ac_coarse, best_ent.tnu, best_ent.w0, best_ent.dw,
                bias, gate, z[0], z[1], z[2], z[3], z[4], 0.04, 0.12,
                _GH_X, _GH_W, True,
            )
            return -fast_corr_score_nb(Y_nc, L, cw)

        res5 = minimize(obj5, x_seed, method="Powell", bounds=bounds5, options={"maxiter": 2, "ftol": 2e-3})
        x_polished = np.asarray(res5.x, dtype=np.float64)

        starts = [
            x_polished,
            np.array([cfg.v_cnp_nom, cfg.dv_nom, 0.0, 0.0, 0.0], dtype=np.float64),
            np.array([vc_ph, cfg.dv_nom, 0.0, de_ph, 0.0], dtype=np.float64),
        ]
        return starts

    def _screen_all_cascades(
        self,
        obs: dict,
        cfg: NuisanceConfig,
        axis_starts: list[np.ndarray],
    ) -> list[tuple[float, CascadeEntry, np.ndarray]]:
        """Stage 1: score all cascades on smoothed maps across multiple axis starts."""
        bias = obs["bias"]
        gate = obs["gate"]
        Y_nc = obs["Y_norm_coarse"]
        cw = obs["col_weights"]

        # Include small dV perturbations around primary axis_starts[0] so cascades with
        # slightly different reset offsets don't suffer a rigid shift penalty in Stage 1
        x0 = axis_starts[0]
        extra_starts = list(axis_starts)
        for dv_fac in (0.97, 1.03):
            x_alt = x0.copy()
            x_alt[1] = np.clip(
                x0[1] * dv_fac,
                cfg.dv_nom * (1.0 - cfg.dv_rel_bound),
                cfg.dv_nom * (1.0 + cfg.dv_rel_bound),
            )
            extra_starts.append(x_alt)

        scored: list[tuple[float, CascadeEntry, np.ndarray]] = []
        for ent in self.bank.entries:
            best_sc = -1e9
            best_x = axis_starts[0]
            for x in extra_starts:
                L = render_from_table_nb(
                    ent.Af_coarse, ent.Ac_coarse, ent.tnu, ent.w0, ent.dw,
                    bias, gate, x[0], x[1], x[2], x[3], x[4], 0.03, 0.12,
                    _GH_X, _GH_W, True,
                )
                sc = fast_corr_score_nb(Y_nc, L, cw)
                if sc > best_sc:
                    best_sc = sc
                    best_x = x
            scored.append((best_sc, ent, best_x))
        scored.sort(key=lambda t: t[0], reverse=True)
        return scored

    def _select_stage2_candidates(
        self,
        screened: list[tuple[float, CascadeEntry, np.ndarray]],
    ) -> list[tuple[float, CascadeEntry, np.ndarray]]:
        """Top-K from Stage 1 plus all grid neighbors of the top-3."""
        selected: dict[str, tuple[float, CascadeEntry, np.ndarray]] = {}
        by_name = {ent.name: (sc, ent, x) for sc, ent, x in screened}

        for sc, ent, x in screened[: self.k_stage2]:
            selected[ent.name] = (sc, ent, x)

        # Add immediate grid neighbors of top-3 to ensure accurate local posterior
        for _, top_ent, _ in screened[:3]:
            for sc, ent, x in screened:
                if ent.name in selected:
                    continue
                if (
                    abs(ent.theta - top_ent.theta) <= 0.021
                    and abs(ent.eps - top_ent.eps) <= 2.01
                    and abs(ent.w0w1 - top_ent.w0w1) < 1e-6
                ):
                    selected[ent.name] = by_name[ent.name]
        # Also add same-(theta, eps) across all w0w1 for the top-2
        for _, top_ent, _ in screened[:2]:
            for sc, ent, x in screened:
                if ent.name in selected:
                    continue
                if abs(ent.theta - top_ent.theta) <= 0.001 and abs(ent.eps - top_ent.eps) <= 1.01:
                    selected[ent.name] = by_name[ent.name]

        out = list(selected.values())
        out.sort(key=lambda t: t[0], reverse=True)
        return out

    def _optimize_candidate(
        self,
        ent: CascadeEntry,
        obs: dict,
        cfg: NuisanceConfig,
        axis_init: np.ndarray,
        smooth_nu: bool,
        maxfev: int,
        x8_init: np.ndarray | None = None,
        bias_stride: int = 1,
        n_alt: int = 2,
    ) -> tuple[float, np.ndarray, tuple[float, float]]:
        """Optimize 8 physical nuisance params for one candidate cascade."""
        Af_bank, Ac_bank = self.bank.ensure_multiscale(ent)
        sig_grid = self.bank.sigma_grid
        bias_full = obs["bias"]
        gate = obs["gate"]
        Y_full = obs["Y_corr"]
        cw = obs["col_weights"]
        use_sp = bool(obs["use_setpoint"] and cfg.use_setpoint_if_available)
        v_set = obs["v_set"]
        i_set = obs["i_set"]
        med_y = obs["med_y"]

        if bias_stride > 1:
            bias = np.ascontiguousarray(bias_full[::bias_stride], dtype=np.float64)
            Y = np.ascontiguousarray(Y_full[::bias_stride, :], dtype=np.float64)
        else:
            bias = bias_full
            Y = Y_full

        bounds = [
            (cfg.v_cnp_nom - cfg.v_cnp_bound, cfg.v_cnp_nom + cfg.v_cnp_bound),
            (cfg.dv_nom * (1.0 - cfg.dv_rel_bound), cfg.dv_nom * (1.0 + cfg.dv_rel_bound)),
            (-cfg.c_nl_bound, cfg.c_nl_bound),
            (-cfg.de0_bound, cfg.de0_bound),
            (-cfg.gamma_bound, cfg.gamma_bound),
            (0.0, min(cfg.sigma_e_max, float(sig_grid[-1]))),
            (0.0, cfg.sigma_nu_max),
            (0.0, cfg.r_cf_max),
        ]

        def eval_nll_on(x: np.ndarray, b_arr: np.ndarray, y_arr: np.ndarray, na: int) -> tuple[float, float, float]:
            L = render_multiscale_nb(
                Af_bank, Ac_bank, sig_grid, ent.tnu, ent.w0, ent.dw,
                b_arr, gate,
                float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]),
                float(x[5]), float(x[6]), float(x[7]),
                _GH_X, _GH_W, smooth_nu,
            )
            nll, b1, b2 = profile_nll_nb(
                y_arr, L, b_arr, cw, use_sp, v_set, i_set,
                cfg.sigma_w, cfg.sigma_f, med_y,
                cfg.b1_prior_sd, cfg.b2_prior_sd, cfg.huber_delta, na,
            )
            pen = self._nuisance_prior_penalty(x, cfg)
            return nll + pen, b1, b2

        if x8_init is None:
            best_x0 = np.array([
                axis_init[0], axis_init[1], axis_init[2], axis_init[3], axis_init[4],
                0.0, 0.0, 0.0,
            ], dtype=np.float64)
            best_v = eval_nll_on(best_x0, bias, Y, n_alt)[0]
            for se, snu, rcf in (
                (0.9, 0.015, 0.10),
                (2.2, 0.035, 0.20),
            ):
                xc = np.array([
                    axis_init[0], axis_init[1], axis_init[2], axis_init[3], axis_init[4],
                    min(se, bounds[5][1]), min(snu, bounds[6][1]), min(rcf, bounds[7][1]),
                ], dtype=np.float64)
                v = eval_nll_on(xc, bias, Y, n_alt)[0]
                if v < best_v:
                    best_v = v
                    best_x0 = xc
        else:
            best_x0 = np.array(
                [np.clip(x8_init[k], bounds[k][0], bounds[k][1]) for k in range(8)],
                dtype=np.float64,
            )

        def obj(x: np.ndarray) -> float:
            return eval_nll_on(x, bias, Y, n_alt)[0]

        res = minimize(
            obj,
            best_x0,
            method="Powell",
            bounds=bounds,
            options={"maxfev": maxfev, "ftol": 2e-3, "xtol": 2e-3},
        )
        x_opt = np.asarray(res.x, dtype=np.float64)
        # Always score final_nll on full bias grid with n_alt=2 for consistent apples-to-apples comparison
        final_nll, b1, b2 = eval_nll_on(x_opt, bias_full, Y_full, 2)
        return float(final_nll), x_opt, (float(b1), float(b2))

    def _compute_posterior(
        self,
        fits: list[CandidateFit],
        cal: PosteriorCalibration,
    ) -> tuple[dict[str, float], float, float, float, float, float, float, str]:
        """Compute scale-invariant Student-t/Jeffreys posterior P(c | D) and summaries."""
        nlls = np.array([f.final_nll for f in fits], dtype=np.float64)
        min_nll = float(np.min(nlls))
        denom = max(min_nll, cal.nll_eps)
        # Scale-invariant log-ratio likelihood (marginalizing unknown noise variance)
        log_w = -0.5 * cal.alpha_eff * np.log((nlls + cal.nll_eps) / (denom + cal.nll_eps))
        log_w -= float(np.max(log_w))
        w = np.exp(log_w)
        w /= float(np.sum(w))

        posterior = {f.name: float(p) for f, p in zip(fits, w)}
        thetas = np.array([f.theta for f in fits], dtype=np.float64)
        epss = np.array([f.eps for f in fits], dtype=np.float64)
        w0s = np.array([f.w0w1 for f in fits], dtype=np.float64)

        if cal.use_bayes_near_decision:
            best_idx = 0
            best_u = -1.0
            for i in range(len(fits)):
                near_mask = (
                    (np.abs(thetas - thetas[i]) <= 0.021)
                    & (np.abs(epss - epss[i]) <= 1.0001)
                    & (np.abs(w0s - w0s[i]) < 1e-6)
                )
                # Slight tie-break toward higher exact posterior probability
                u = float(np.sum(w[near_mask])) + 1e-3 * float(w[i])
                if u > best_u:
                    best_u = u
                    best_idx = i
        else:
            best_idx = int(np.argmax(w))

        pred_t = float(thetas[best_idx])
        pred_e = float(epss[best_idx])
        pred_w = float(w0s[best_idx])

        # Posterior RMS around the predicted point + calibration floor
        t_sig = math.sqrt(float(np.sum(w * (thetas - pred_t) ** 2)) + cal.theta_floor ** 2)
        e_sig = math.sqrt(float(np.sum(w * (epss - pred_e) ** 2)) + cal.eps_floor ** 2)
        w_sig = math.sqrt(float(np.sum(w * (w0s - pred_w) ** 2)) + cal.w0w1_floor ** 2)

        return posterior, pred_t, pred_e, pred_w, t_sig, e_sig, w_sig, fits[best_idx].name

    def fit(
        self,
        didv: np.ndarray,
        bias: np.ndarray,
        gate: np.ndarray,
        current: np.ndarray | None = None,
        v_set: float = -75.0,
        i_set: float = -0.55,
        cfg: NuisanceConfig | None = None,
        level: str | None = None,
        col_mask: np.ndarray | None = None,
        exact_stage3: bool = True,
    ) -> InverseResult:
        """Infer (theta, eps, w0w1) and posterior from an STM cascade map."""
        if cfg is None:
            cfg = NuisanceConfig.for_pseudo_level(level)

        obs = preprocess_observation(didv, bias, gate, current=current, v_set=v_set, i_set=i_set)
        if col_mask is not None:
            obs["col_weights"] = obs["col_weights"] * np.asarray(col_mask, dtype=np.float64)

        # Stage 0: PH symmetry center
        ph_init = estimate_ph_center(
            obs["Y_norm_coarse"], obs["bias"], obs["gate"],
            cfg.v_cnp_nom, cfg.v_cnp_bound, cfg.de0_bound,
        )

        # Stage 1: Global coarse axis search + screen all cascades
        axis_starts = self._coarse_axis_search(obs, cfg, ph_init)
        screened = self._screen_all_cascades(obs, cfg, axis_starts)
        stage2_cands = self._select_stage2_candidates(screened)

        # Stage 2: Smooth-nu 8-param optimization on selected candidates (strided bias for speed)
        stage2_results: list[tuple[float, float, CascadeEntry, np.ndarray, tuple[float, float]]] = []
        for idx_c, (coarse_sc, ent, x5_init) in enumerate(stage2_cands):
            nll2, x8, bg = self._optimize_candidate(
                ent, obs, cfg, x5_init, smooth_nu=True, maxfev=160, bias_stride=2, n_alt=1,
            )
            # For top-5 candidates, also check nominal start if x5_init was far from nominal
            if idx_c < 5 and np.linalg.norm(x5_init - axis_starts[1]) > 0.2:
                nll_alt, x8_alt, bg_alt = self._optimize_candidate(
                    ent, obs, cfg, axis_starts[1], smooth_nu=True, maxfev=120, bias_stride=2, n_alt=1,
                )
                if nll_alt < nll2:
                    nll2, x8, bg = nll_alt, x8_alt, bg_alt
            stage2_results.append((nll2, coarse_sc, ent, x8, bg))

        stage2_results.sort(key=lambda t: t[0])

        # Self-healing neighbor expansion: ensure all immediate grid neighbors of the Stage-2 winner
        # are evaluated using the winner's optimized nuisance vector (catches Stage-1 rank misses)
        seen_s2 = {t[2].name for t in stage2_results}
        win_ent = stage2_results[0][2]
        win_x8 = stage2_results[0][3]
        coarse_by_name = {ent.name: sc for sc, ent, _ in screened}
        for ent in self.bank.entries:
            if ent.name in seen_s2:
                continue
            is_neighbor = (
                abs(ent.theta - win_ent.theta) <= 0.021
                and abs(ent.eps - win_ent.eps) <= 2.01
                and abs(ent.w0w1 - win_ent.w0w1) < 1e-6
            ) or (
                abs(ent.theta - win_ent.theta) <= 0.001
                and abs(ent.eps - win_ent.eps) <= 1.01
            )
            if is_neighbor:
                nll_nb, x8_nb, bg_nb = self._optimize_candidate(
                    ent, obs, cfg, win_x8[:5], smooth_nu=True, maxfev=140,
                    x8_init=win_x8, bias_stride=2, n_alt=1,
                )
                stage2_results.append((nll_nb, coarse_by_name.get(ent.name, 0.0), ent, x8_nb, bg_nb))
                seen_s2.add(ent.name)

        stage2_results.sort(key=lambda t: t[0])

        # Stage 3: Exact discrete-nu refinement on top-K_stage3 (matching _pseudoexp.py)
        best_x8_global = stage2_results[0][3]
        final_fits: list[CandidateFit] = []
        for idx_c, (nll2, coarse_sc, ent, x8, bg) in enumerate(stage2_results):
            if exact_stage3 and idx_c < self.k_stage3:
                nll3, x8_3, bg3 = self._optimize_candidate(
                    ent, obs, cfg, x8[:5], smooth_nu=False, maxfev=140,
                    x8_init=x8, bias_stride=1, n_alt=2,
                )
                if idx_c > 0:
                    nll3_g, x8_3g, bg3_g = self._optimize_candidate(
                        ent, obs, cfg, best_x8_global[:5], smooth_nu=False, maxfev=100,
                        x8_init=best_x8_global, bias_stride=1, n_alt=2,
                    )
                    if nll3_g < nll3:
                        nll3, x8_3, bg3 = nll3_g, x8_3g, bg3_g
                fin_nll = nll3
                fin_x8 = x8_3
                fin_bg = bg3
            else:
                # Evaluate at smooth_nu=False (single point) if exact_stage3 is on so scale matches!
                if exact_stage3:
                    Af_bank, Ac_bank = self.bank.ensure_multiscale(ent)
                    L = render_multiscale_nb(
                        Af_bank, Ac_bank, self.bank.sigma_grid, ent.tnu, ent.w0, ent.dw,
                        obs["bias"], obs["gate"],
                        float(x8[0]), float(x8[1]), float(x8[2]), float(x8[3]), float(x8[4]),
                        float(x8[5]), float(x8[6]), float(x8[7]),
                        _GH_X, _GH_W, False,
                    )
                    nll_pt, b1, b2 = profile_nll_nb(
                        obs["Y_corr"], L, obs["bias"], obs["col_weights"],
                        bool(obs["use_setpoint"] and cfg.use_setpoint_if_available),
                        obs["v_set"], obs["i_set"],
                        cfg.sigma_w, cfg.sigma_f, obs["med_y"],
                        cfg.b1_prior_sd, cfg.b2_prior_sd, cfg.huber_delta, 2,
                    )
                    fin_nll = float(nll_pt + self._nuisance_prior_penalty(x8, cfg))
                    fin_x8 = x8
                    fin_bg = (float(b1), float(b2))
                else:
                    fin_nll = nll2
                    fin_x8 = x8
                    fin_bg = bg

            params_dict = {
                "V_cnp": float(fin_x8[0]),
                "dV_per_nu": float(fin_x8[1]),
                "c_nl": float(fin_x8[2]),
                "dE0": float(fin_x8[3]),
                "gamma_tip": float(fin_x8[4]),
                "sigma_E_eff": float(fin_x8[5]),
                "sigma_nu": float(fin_x8[6]),
                "r_cf": float(fin_x8[7]),
                "tau_b1": float(fin_bg[0]),
                "tau_b2": float(fin_bg[1]),
            }
            final_fits.append(
                CandidateFit(
                    name=ent.name,
                    theta=ent.theta,
                    eps=ent.eps,
                    w0w1=ent.w0w1,
                    coarse_corr=float(coarse_sc),
                    stage2_nll=float(nll2),
                    final_nll=float(fin_nll),
                    params=params_dict,
                )
            )

        final_fits.sort(key=lambda f: f.final_nll)
        posterior, pt, pe, pw, ts, es, ws, map_name = self._compute_posterior(
            final_fits, self.calibration,
        )
        return InverseResult(
            theta=pt,
            eps=pe,
            w0w1=pw,
            theta_sigma=ts,
            eps_sigma=es,
            w0w1_sigma=ws,
            map_cascade=map_name,
            posterior=posterior,
            candidates=final_fits,
            best_params=final_fits[0].params,
            ph_init=ph_init,
        )
