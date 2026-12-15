"""Task 3: Strict blind real-experiment fitting & CT-QMC solver-bias calibration.

STRICT BLINDNESS GUARANTEE:
- `load_experiment_blind` and `fit_experiment_blind` NEVER read or access
  `twist_angle_deg` from `meta.json` or `panel_meta`.
- Post-fit unblinding is isolated exclusively in `unblind_comparison`, called
  only after all blind fits have been computed and saved.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

import cascade_hunters as ch
from .forward_fast import CascadeBank, _GH_W, _GH_X, preprocess_observation, profile_nll_nb, render_multiscale_nb
from .inverse import CascadeInverseSolver, NuisanceConfig, PosteriorCalibration


def load_experiment_blind(dataset: str, panel: str) -> dict[str, Any]:
    """Load an experimental panel WITHOUT touching any `twist_angle_deg` field.

    Returns standardized `(bias, gate, didv, current, v_cnp_nom, dv_nom, T_K, mode_note)`.
    For datasets with bias-dependent filling (`nu_2d` in zhang2026 / xiao2026),
    regrids `didv` cleanly onto a uniform `(bias, nu)` grid where `gate == nu`.
    """
    d = ch.io.data_dir() / "experiment" / dataset
    npz = np.load(d / f"{panel}.npz")
    arrays = {k: np.asarray(npz[k], dtype=np.float64) for k in npz.files}

    # Read ONLY gate_to_filling calibration and temperature from meta.json; never touch twist_angle_deg
    raw_meta = json.loads((d / "meta.json").read_text())
    pmeta = raw_meta.get("panels", {}).get(panel, {})
    cal = pmeta.get("gate_to_filling") or {}
    temp = pmeta.get("temperature_K", raw_meta.get("temperature_K"))

    if "nu_2d" in arrays and "didv" in arrays and "bias" in arrays:
        # Bias-dependent gate capacitance (zhang2026 fig1b, xiao2026 fig4a/4b):
        # Regrid each bias row from nu_2d[i, :] onto a regular nu grid [-3.6, +3.6]
        bias = arrays["bias"]
        didv_raw = arrays["didv"]
        nu_2d = arrays["nu_2d"]
        sel_b = np.abs(bias) <= 75.0
        bias = bias[sel_b]
        didv_raw = didv_raw[sel_b, :]
        nu_2d = nu_2d[sel_b, :]
        nu_lo = max(-3.6, float(np.nanpercentile(nu_2d, 2)))
        nu_hi = min(3.6, float(np.nanpercentile(nu_2d, 98)))
        nu_grid = np.linspace(nu_lo, nu_hi, 91)
        didv_reg = np.zeros((len(bias), len(nu_grid)), dtype=np.float64)
        for i in range(len(bias)):
            row_nu = nu_2d[i]
            row_y = didv_raw[i]
            order = np.argsort(row_nu)
            didv_reg[i] = np.interp(nu_grid, row_nu[order], row_y[order], left=np.nan, right=np.nan)
        # Keep columns that are finite for at least 90% of bias rows
        good_col = np.mean(np.isfinite(didv_reg), axis=0) >= 0.90
        nu_grid = nu_grid[good_col]
        didv_reg = np.nan_to_num(didv_reg[:, good_col], nan=0.0)
        return {
            "dataset": dataset,
            "panel": panel,
            "bias": bias,
            "gate": nu_grid,
            "didv": didv_reg,
            "current": None,
            "v_cnp_nom": 0.0,
            "dv_nom": 1.0,
            "temperature_K": temp,
            "regridded_from_nu2d": True,
        }

    bias = arrays["bias"]
    gate = arrays["gate"]
    didv = arrays["didv"]
    current = arrays.get("current")

    # Ensure bias & gate are sorted ascending
    if bias[0] > bias[-1]:
        bias = bias[::-1].copy()
        didv = didv[::-1, :].copy()
        if current is not None:
            current = current[::-1, :].copy()
    if gate[0] > gate[-1]:
        gate = gate[::-1].copy()
        didv = didv[:, ::-1].copy()
        if current is not None:
            current = current[:, ::-1].copy()

    # Extract nominal gate calibration (never twist angle)
    if "V_g_nu_minus4" in cal and "V_g_nu_plus4" in cal:
        v_cnp_nom = 0.5 * (float(cal["V_g_nu_minus4"]) + float(cal["V_g_nu_plus4"]))
        dv_nom = (float(cal["V_g_nu_plus4"]) - float(cal["V_g_nu_minus4"])) / 8.0
    elif "V_g_cnp" in cal and "V_per_nu" in cal:
        v_cnp_nom = float(cal["V_g_cnp"])
        dv_nom = float(cal["V_per_nu"])
    else:
        v_cnp_nom = 0.0
        dv_nom = 9.5

    # Restrict to |bias| <= 75 mV and |nu_nom| <= 3.7 (inside flat-band cascade, avoiding remote bands)
    sel_b = np.abs(bias) <= 75.5
    nu_nom = (gate - v_cnp_nom) / dv_nom
    sel_g = (nu_nom >= -3.75) & (nu_nom <= 3.75)
    bias = bias[sel_b]
    gate = gate[sel_g]
    didv = didv[np.ix_(sel_b, sel_g)]
    if current is not None:
        current = current[np.ix_(sel_b, sel_g)]

    # Downsample very dense gate/bias maps moderately to ~100-150 cols & <=200 bias pts for uniform weighting
    if len(gate) > 140:
        stride_g = max(1, len(gate) // 110)
        gate = gate[::stride_g].copy()
        didv = didv[:, ::stride_g].copy()
        if current is not None:
            current = current[:, ::stride_g].copy()
    if len(bias) > 220:
        stride_b = max(1, len(bias) // 180)
        bias = bias[::stride_b].copy()
        didv = didv[::stride_b, :].copy()
        if current is not None:
            current = current[::stride_b, :].copy()

    return {
        "dataset": dataset,
        "panel": panel,
        "bias": np.ascontiguousarray(bias, dtype=np.float64),
        "gate": np.ascontiguousarray(gate, dtype=np.float64),
        "didv": np.ascontiguousarray(didv, dtype=np.float64),
        "current": None if current is None else np.ascontiguousarray(current, dtype=np.float64),
        "v_cnp_nom": float(v_cnp_nom),
        "dv_nom": float(dv_nom),
        "temperature_K": temp,
        "regridded_from_nu2d": False,
    }


def _quadratic_offgrid_estimate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate continuous off-grid (theta*, eps*) via weighted local quadratic fit per w0w1."""
    best = candidates[0]
    w_best = best["w0w1"]
    same_w = [c for c in candidates if abs(c["w0w1"] - w_best) < 1e-6]
    # Posterior-weighted continuous mean over all evaluated candidates using gentle alpha=20
    nlls = np.array([c["final_nll"] for c in candidates], dtype=np.float64)
    min_nll = float(np.min(nlls))
    log_w = -0.5 * 25.0 * np.log((nlls + 1e-6) / (min_nll + 1e-6))
    log_w -= float(np.max(log_w))
    w = np.exp(log_w)
    w /= float(np.sum(w))
    t_arr = np.array([c["theta"] for c in candidates], dtype=np.float64)
    e_arr = np.array([c["eps"] for c in candidates], dtype=np.float64)
    w_arr = np.array([c["w0w1"] for c in candidates], dtype=np.float64)
    t_mean = float(np.sum(w * t_arr))
    e_mean = float(np.sum(w * e_arr))
    w_mean = float(np.sum(w * w_arr))
    t_std = float(np.sqrt(np.sum(w * (t_arr - t_mean) ** 2)))
    e_std = float(np.sqrt(np.sum(w * (e_arr - e_mean) ** 2)))
    w_std = float(np.sqrt(np.sum(w * (w_arr - w_mean) ** 2)))

    # Local 2D quadratic interpolation around best node in same w0w1 slice
    t_quad, e_quad = best["theta"], best["eps"]
    local = [
        c for c in same_w
        if abs(c["theta"] - best["theta"]) <= 0.021 and abs(c["eps"] - best["eps"]) <= 2.01
    ]
    if len(local) >= 6:
        X = np.array([
            [1.0, c["theta"] - best["theta"], c["eps"] - best["eps"],
             (c["theta"] - best["theta"]) ** 2,
             (c["theta"] - best["theta"]) * (c["eps"] - best["eps"]),
             (c["eps"] - best["eps"]) ** 2]
            for c in local
        ])
        y = np.array([c["final_nll"] for c in local], dtype=np.float64)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        H = np.array([[2 * coef[3], coef[4]], [coef[4], 2 * coef[5]]])
        g = np.array([coef[1], coef[2]])
        eigvals = np.linalg.eigvalsh(H)
        if np.all(eigvals > 1e-6):
            step = -np.linalg.solve(H, g)
            # Clamp step within 1 grid cell
            step[0] = float(np.clip(step[0], -0.02, 0.02))
            step[1] = float(np.clip(step[1], -1.0, 1.0))
            t_quad = float(np.clip(best["theta"] + step[0], 1.00, 1.10))
            e_quad = float(np.clip(best["eps"] + step[1], 4.0, 10.0))

    return {
        "map_theta": float(best["theta"]),
        "map_eps": float(best["eps"]),
        "map_w0w1": float(best["w0w1"]),
        "posterior_mean_theta": round(t_mean, 4),
        "posterior_std_theta": round(t_std, 4),
        "posterior_mean_eps": round(e_mean, 3),
        "posterior_std_eps": round(e_std, 3),
        "posterior_mean_w0w1": round(w_mean, 4),
        "posterior_std_w0w1": round(w_std, 4),
        "quad_offgrid_theta": round(t_quad, 4),
        "quad_offgrid_eps": round(e_quad, 3),
    }


def fit_map_blind(
    didv: np.ndarray,
    bias: np.ndarray,
    gate: np.ndarray,
    v_cnp_nom: float,
    dv_nom: float,
    bank: CascadeBank,
    label: str = "",
    side: str = "full",
    score_all_86: bool = True,
    dv_rel_bound: float = 0.20,
    de0_bound: float = 8.0,
) -> dict[str, Any]:
    """Fit a real STM or QMC cascade map strictly blindly against the full IPT grid.

    Uses free per-column scaling (`use_setpoint=False`) so results do not assume
    a particular STM setpoint convention and are comparable across all devices.
    `side` in {"full", "electron" (nu >= 0), "hole" (nu <= 0)}.
    """
    nu_nom = (gate - v_cnp_nom) / dv_nom
    if side == "electron":
        col_mask = (nu_nom >= -0.05).astype(np.float64)
    elif side == "hole":
        col_mask = (nu_nom <= 0.05).astype(np.float64)
    else:
        col_mask = np.ones_like(gate, dtype=np.float64)

    if col_mask.sum() < 8:
        return {"label": label, "side": side, "skipped": True, "reason": "insufficient columns"}

    cfg = NuisanceConfig.for_experiment(
        v_cnp_nom=v_cnp_nom,
        dv_nom=dv_nom,
        dv_rel_bound=dv_rel_bound,
        de0_bound=de0_bound,
        use_setpoint=False,
    )
    k2 = len(bank.entries) if score_all_86 else 24
    solver = CascadeInverseSolver(
        bank=bank,
        calibration=PosteriorCalibration(alpha_eff=25.0, theta_floor=0.005, eps_floor=0.25, w0w1_floor=0.02),
        k_stage2=k2,
        k_stage3=12,
    )
    res = solver.fit(
        didv, bias, gate, current=None, cfg=cfg, col_mask=col_mask, exact_stage3=False,
    )

    # Also compute Pearson correlation of the best warped forward render vs observed
    best_ent = bank.by_name[res.map_cascade]
    Af_b, Ac_b = bank.ensure_multiscale(best_ent)
    bp = res.best_params
    L_best = render_multiscale_nb(
        Af_b, Ac_b, bank.sigma_grid, best_ent.tnu, best_ent.w0, best_ent.dw,
        bias, gate,
        bp["V_cnp"], bp["dV_per_nu"], bp["c_nl"], bp["dE0"], bp["gamma_tip"],
        bp["sigma_E_eff"], bp["sigma_nu"], bp["r_cf"], _GH_X, _GH_W, True,
    )
    u = bias / 100.0
    tau = np.exp(bp["tau_b1"] * u + bp["tau_b2"] * u * u)
    pred = tau[:, None] * L_best
    # Column-normalized Pearson correlation on masked columns
    m_idx = col_mask > 0.5
    Y_pos = np.clip(didv[:, m_idx], 0.0, None)
    P_pos = np.clip(pred[:, m_idx], 0.0, None)
    Yn = Y_pos / (Y_pos.mean(axis=0, keepdims=True) + 1e-12)
    Pn = P_pos / (P_pos.mean(axis=0, keepdims=True) + 1e-12)
    yc = (Yn - Yn.mean()).ravel()
    pc = (Pn - Pn.mean()).ravel()
    corr_warped = float(yc @ pc / (np.linalg.norm(yc) * np.linalg.norm(pc) + 1e-12))

    cands_out = [
        {
            "name": c.name,
            "theta": c.theta,
            "eps": c.eps,
            "w0w1": c.w0w1,
            "coarse_corr": round(c.coarse_corr, 4),
            "final_nll": round(c.final_nll, 2),
        }
        for c in res.candidates
    ]
    summary = _quadratic_offgrid_estimate(cands_out)
    return {
        "label": label,
        "side": side,
        "n_cols_used": int(m_idx.sum()),
        "map_cascade": res.map_cascade,
        "summary": summary,
        "warped_pearson_r": round(corr_warped, 4),
        "best_nll": round(res.candidates[0].final_nll, 2),
        "runner_up_nll": round(res.candidates[1].final_nll, 2) if len(res.candidates) > 1 else None,
        "best_params": {k: round(v, 5) for k, v in bp.items()},
        "top10": cands_out[:10],
        "all_candidates": cands_out,
    }


def unblind_comparison(blind_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """POST-FIT ONLY: compare saved blind fits against authors' `twist_angle_deg`."""
    rows = []
    for item in blind_results:
        ds = item.get("dataset")
        panel = item.get("panel")
        if not ds or not panel or item.get("skipped"):
            continue
        d = ch.io.data_dir() / "experiment" / ds
        meta = json.loads((d / "meta.json").read_text())
        pmeta = meta.get("panels", {}).get(panel, {})
        ta = pmeta.get("twist_angle_deg", meta.get("twist_angle_deg"))
        s = item["summary"]
        rows.append({
            "dataset": ds,
            "panel": panel,
            "side": item.get("side", "full"),
            "authors_twist_angle_deg": ta,
            "blind_map_theta_deg": s["map_theta"],
            "blind_mean_theta_deg": s["posterior_mean_theta"],
            "blind_std_theta_deg": s["posterior_std_theta"],
            "blind_quad_theta_deg": s["quad_offgrid_theta"],
            "blind_map_eps": s["map_eps"],
            "blind_mean_eps": s["posterior_mean_eps"],
            "blind_map_w0w1": s["map_w0w1"],
            "warped_pearson_r": item.get("warped_pearson_r", item.get("coarse_corr")),
            "delta_theta_map_deg": (
                round(s["map_theta"] - float(ta), 4)
                if isinstance(ta, (int, float)) else None
            ),
            "delta_theta_mean_deg": (
                round(s["posterior_mean_theta"] - float(ta), 4)
                if isinstance(ta, (int, float)) else None
            ),
        })
    return rows
