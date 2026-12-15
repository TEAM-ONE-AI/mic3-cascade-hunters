#!/usr/bin/env python3
"""Task 1: Quantitative Theory vs. Experiment Cascade & Compressibility Comparison.

Compares:
1. All 6 CT-QMC reference cascades (cascade_plot_1..6, incl. plot_4 G & K) +
   3 CT-QMC temperature sets (temperature_plot_1..3).
2. Key IPT reference cascades (th1.04_xi10_eps6, th1.06_xi10_eps6, plus eps scaling)
   and the full 86-cascade IPT scaling grid -> results/task1/ipt_grid_features.csv.
3. Real experimental STM/QTM spectral maps (wong2020, oh2021, choi2021natphys,
   zhang2026, xiao2026) and chemical-potential / compressibility measurements
   (xiao2026, zhang2026, yu2022).
4. Explicit IPT vs. CT-QMC quantitative bias table -> results/task1/ipt_vs_qmc_bias.json.

STRICT SCIENTIFIC BLINDNESS:
Never reads, logs, prints, or retains ``twist_angle_deg`` from any experimental
``meta.json`` or ``panel_meta``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from cascade_hunters import io as ch_io

from mic3.features import (
    extract_all_features,
    extract_compressibility_features,
    extract_mu_features,
)
from mic3.qmc import (
    list_qmc_cascades,
    list_qmc_temperatures,
    load_qmc_cascade,
    load_qmc_temperature,
)


def _strip_blinded_keys(obj: Any) -> Any:
    """Recursively drop any metadata key mentioning twist or angle."""
    if isinstance(obj, dict):
        return {
            k: _strip_blinded_keys(v)
            for k, v in obj.items()
            if "twist" not in str(k).lower() and "angle" not in str(k).lower()
        }
    if isinstance(obj, list):
        return [_strip_blinded_keys(v) for v in obj]
    return obj


def load_experiment_blind(dataset: str, panel: str) -> dict[str, Any]:
    """Load an experimental panel strictly without accessing twist_angle_deg."""
    folder = ch_io.data_dir() / "experiment" / dataset
    npz = np.load(folder / f"{panel}.npz")
    out: dict[str, Any] = {k: np.asarray(npz[k]) for k in npz.files}

    raw_meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    raw_panel_meta = raw_meta.get("panels", {}).get(panel, {})
    # Retain ONLY calibration and units metadata; never read twist_angle_deg
    safe_panel_meta = _strip_blinded_keys(
        {
            k: raw_panel_meta[k]
            for k in ("gate_to_filling", "units", "note")
            if k in raw_panel_meta
        }
    )
    out["panel_meta"] = safe_panel_meta
    return out


def deshear_nu_2d_map(
    M: np.ndarray,
    E: np.ndarray,
    nu_2d: np.ndarray,
    *,
    emax: float = 65.0,
    nu_limit: float = 4.0,
    dnu: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate a bias-sheared map M(E, gate) with per-pixel nu_2d onto a regular (E, nu) grid."""
    sel_e = np.abs(E) <= float(emax) + 1e-9
    E_s = np.asarray(E[sel_e], dtype=float)
    M_s = np.asarray(M[sel_e], dtype=float)
    nu_s = np.asarray(nu_2d[sel_e], dtype=float)

    # Common filling overlap across all selected bias rows, clamped to [-nu_limit, nu_limit]
    nu_lo = max(-float(nu_limit), float(np.max(np.min(nu_s, axis=1))))
    nu_hi = min(float(nu_limit), float(np.min(np.max(nu_s, axis=1))))
    n_pts = max(int(round((nu_hi - nu_lo) / dnu)) + 1, 21)
    nu_grid = np.linspace(nu_lo, nu_hi, n_pts)

    M_reg = np.empty((len(E_s), n_pts), dtype=float)
    for i in range(len(E_s)):
        row_nu = nu_s[i]
        row_m = M_s[i]
        if row_nu[-1] < row_nu[0]:
            row_nu = row_nu[::-1]
            row_m = row_m[::-1]
        M_reg[i] = np.interp(nu_grid, row_nu, row_m)
    return M_reg, E_s, nu_grid


def restrict_nu(
    M: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    nu_limit: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restrict a map M(E, nu) to |nu| <= nu_limit (sorted ascending in nu)."""
    order = np.argsort(nu, kind="mergesort")
    nu_o = np.asarray(nu, dtype=float)[order]
    M_o = np.asarray(M, dtype=float)[:, order]
    sel = np.abs(nu_o) <= float(nu_limit) + 1e-9
    return M_o[:, sel], np.asarray(E, dtype=float), nu_o[sel]


def compute_ipt_vs_qmc_bias(
    qmc_ref: dict[str, Any],
    ipt_feats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact quantitative IPT vs CT-QMC bias table against cascade_plot_2 (THF 0% strain 11.6K)."""
    inner_sectors = [f"({k},{k + 1})" for k in (-3, -2, -1, 0, 1, 2)]
    nonzero_ints = ["-3", "-2", "-1", "1", "2", "3"]
    all_ints = ["-3", "-2", "-1", "0", "1", "2", "3"]

    comparisons: dict[str, Any] = {}
    for ipt_name, f_ipt in ipt_feats.items():
        # 1. Pinned window width bias (IPT - QMC), per sector and mean
        sec_w_diff: dict[str, dict[str, float]] = {}
        w_diffs_disc = []
        w_diffs_interp = []
        for sec in inner_sectors:
            wq = qmc_ref["pinned"]["by_sector"].get(sec)
            wi = f_ipt["pinned"]["by_sector"].get(sec)
            if wq is not None and wi is not None:
                d_disc = float(wi["width"] - wq["width"])
                d_interp = float(wi["width_interp"] - wq["width_interp"])
                w_diffs_disc.append(d_disc)
                w_diffs_interp.append(d_interp)
                sec_w_diff[sec] = {
                    "qmc_width_nu": wq["width"],
                    "ipt_width_nu": wi["width"],
                    "delta_width_nu": round(d_disc, 5),
                    "qmc_width_interp_nu": wq["width_interp"],
                    "ipt_width_interp_nu": wi["width_interp"],
                    "delta_width_interp_nu": round(d_interp, 5),
                    "width_ratio_interp": round(wi["width_interp"] / max(wq["width_interp"], 1e-9), 4),
                }

        # 2. Reset filling position bias (IPT - QMC)
        int_reset_diff: dict[str, dict[str, Any]] = {}
        depin_outward_deltas = []
        repin_outward_deltas = []
        unpinned_deltas = []
        for k_str in nonzero_ints:
            rq = qmc_ref["resets"]["by_integer"].get(k_str)
            ri = f_ipt["resets"]["by_integer"].get(k_str)
            if rq is None or ri is None:
                continue
            k_val = int(k_str)
            sgn = 1.0 if k_val > 0 else -1.0
            d_depin_out = None
            if rq["delta_nu_depin"] is not None and ri["delta_nu_depin"] is not None:
                # Outward coordinate: negative delta means IPT depins EARLIER (closer to 0) than QMC
                d_depin_out = float(sgn * (ri["delta_nu_depin"] - rq["delta_nu_depin"]))
                depin_outward_deltas.append(d_depin_out)
            d_repin_out = None
            if rq["delta_nu_repin_edge"] is not None and ri["delta_nu_repin_edge"] is not None:
                # Outward coordinate: positive delta means IPT re-pins LATER (wider Mott zone) than QMC
                d_repin_out = float(sgn * (ri["delta_nu_repin_edge"] - rq["delta_nu_repin_edge"]))
                repin_outward_deltas.append(d_repin_out)
            d_unpin = None
            if rq["unpinned_zone_width"] is not None and ri["unpinned_zone_width"] is not None:
                d_unpin = float(ri["unpinned_zone_width"] - rq["unpinned_zone_width"])
                unpinned_deltas.append(d_unpin)

            int_reset_diff[k_str] = {
                "qmc_nu_depin": rq["nu_depin"],
                "ipt_nu_depin": ri["nu_depin"],
                "delta_outward_depin_nu": round(d_depin_out, 5) if d_depin_out is not None else None,
                "qmc_nu_repin_edge": rq["nu_repin_edge"],
                "ipt_nu_repin_edge": ri["nu_repin_edge"],
                "delta_outward_repin_nu": round(d_repin_out, 5) if d_repin_out is not None else None,
                "qmc_unpinned_width_nu": rq["unpinned_zone_width"],
                "ipt_unpinned_width_nu": ri["unpinned_zone_width"],
                "delta_unpinned_width_nu": round(d_unpin, 5) if d_unpin is not None else None,
            }

        # 3. Branch energy ratios & Hubbard splitting ratios
        sec_branch_diff: dict[str, dict[str, float]] = {}
        branch_ratios = []
        for sec in inner_sectors:
            bq = qmc_ref["branches"]["sectors"].get(sec)
            bi = f_ipt["branches"]["sectors"].get(sec)
            if bq is not None and bi is not None and bq["E_max_abs_meV"] > 1e-6:
                ratio = float(bi["E_max_abs_meV"] / bq["E_max_abs_meV"])
                branch_ratios.append(ratio)
                sec_branch_diff[sec] = {
                    "qmc_E_max_abs_meV": bq["E_max_abs_meV"],
                    "ipt_E_max_abs_meV": bi["E_max_abs_meV"],
                    "delta_E_max_meV": round(bi["E_max_abs_meV"] - bq["E_max_abs_meV"], 4),
                    "ratio_ipt_over_qmc": round(ratio, 4),
                }

        hubbard_diff: dict[str, dict[str, Any]] = {}
        dh_ratios = []
        for k_str in all_ints:
            hq = qmc_ref["branches"]["hubbard_splitting"].get(k_str)
            hi = f_ipt["branches"]["hubbard_splitting"].get(k_str)
            if hq and hi and hq["Delta_H_meV"] and hi["Delta_H_meV"]:
                ratio = float(hi["Delta_H_meV"] / hq["Delta_H_meV"])
                dh_ratios.append(ratio)
                hubbard_diff[k_str] = {
                    "qmc_Delta_H_meV": hq["Delta_H_meV"],
                    "ipt_Delta_H_meV": hi["Delta_H_meV"],
                    "delta_Delta_H_meV": round(hi["Delta_H_meV"] - hq["Delta_H_meV"], 4),
                    "ratio_ipt_over_qmc": round(ratio, 4),
                }

        q_pfrac = qmc_ref["pinned"]["pinned_fraction"]
        i_pfrac = f_ipt["pinned"]["pinned_fraction"]
        q_bmean = qmc_ref["branches"]["mean_inner_branch_max_meV"]
        i_bmean = f_ipt["branches"]["mean_inner_branch_max_meV"]

        comparisons[ipt_name] = {
            "summary": {
                "qmc_pinned_fraction": q_pfrac,
                "ipt_pinned_fraction": i_pfrac,
                "delta_pinned_fraction": round(i_pfrac - q_pfrac, 5),
                "mean_delta_pinned_width_nu": round(float(np.mean(w_diffs_disc)), 5) if w_diffs_disc else None,
                "mean_delta_pinned_width_interp_nu": round(float(np.mean(w_diffs_interp)), 5) if w_diffs_interp else None,
                "mean_pinned_width_ratio_interp": round(
                    f_ipt["pinned"]["mean_inner_window_width_interp_nu"]
                    / max(qmc_ref["pinned"]["mean_inner_window_width_interp_nu"], 1e-9),
                    4,
                ),
                "mean_delta_outward_depin_nu": (
                    round(float(np.mean(depin_outward_deltas)), 5) if depin_outward_deltas else None
                ),
                "mean_delta_outward_repin_nu": (
                    round(float(np.mean(repin_outward_deltas)), 5) if repin_outward_deltas else None
                ),
                "mean_delta_unpinned_zone_width_nu": (
                    round(float(np.mean(unpinned_deltas)), 5) if unpinned_deltas else None
                ),
                "qmc_mean_inner_branch_max_meV": q_bmean,
                "ipt_mean_inner_branch_max_meV": i_bmean,
                "branch_energy_ratio_mean": round(float(np.mean(branch_ratios)), 4) if branch_ratios else None,
                "branch_energy_ratio_global": (
                    round(i_bmean / q_bmean, 4) if (q_bmean and i_bmean) else None
                ),
                "hubbard_splitting_ratio_mean": round(float(np.mean(dh_ratios)), 4) if dh_ratios else None,
                "Delta_H_cnp_ratio": (
                    hubbard_diff["0"]["ratio_ipt_over_qmc"] if "0" in hubbard_diff else None
                ),
            },
            "by_sector_pinned_width": sec_w_diff,
            "by_integer_resets": int_reset_diff,
            "by_sector_branch_energy": sec_branch_diff,
            "by_integer_hubbard_splitting": hubbard_diff,
        }

    return {
        "qmc_reference": {
            "name": "cascade_plot_2",
            "model": "THF",
            "strain_pct": 0.0,
            "T_K": 11.6,
            "order": "symmetric",
        },
        "sign_conventions": {
            "delta_pinned_width_nu": "IPT - QMC (< 0 means IPT pinned windows are narrower)",
            "delta_outward_depin_nu": "sgn(k) * (nu_depin_IPT - nu_depin_QMC) (< 0 means IPT depins/resets earlier before integer |k|)",
            "delta_outward_repin_nu": "sgn(k) * (nu_repin_IPT - nu_repin_QMC) (> 0 means IPT re-pins later after integer |k|, wider Mott zone)",
            "branch_energy_ratio": "E_branch_IPT / E_branch_QMC (> 1 means IPT overestimates Hubbard/branch energy scale)",
        },
        "units": {"nu": "electrons_per_moire_cell", "energy": "meV", "ratio": "dimensionless"},
        "comparisons": comparisons,
    }


def summarize_qmc_temperatures() -> dict[str, Any]:
    """Summarize thermal melting of zero-energy spectral weight across temperature_plot_1..3."""
    out: dict[str, Any] = {}
    for name in list_qmc_temperatures():
        tm = load_qmc_temperature(name)
        idx_zero = int(np.argmin(np.abs(tm.w)))
        a_zero = tm.A[idx_zero, :]
        # Low-T vs high-T spectral weight at E_F
        a_low = float(a_zero[0])
        a_high = float(a_zero[-1])
        # Coherence scale T_coh where A(0, T) drops halfway from low-T value to high-T value
        target = 0.5 * (a_low + a_high)
        if a_low > a_high:
            cross_idx = np.where(a_zero <= target)[0]
            t_half = float(tm.T_K[cross_idx[0]]) if len(cross_idx) > 0 else None
        else:
            t_half = None
        out[name] = {
            "nu": tm.nu,
            "T_range_K": [round(float(tm.T_K[0]), 2), round(float(tm.T_K[-1]), 2)],
            "n_T": int(len(tm.T_K)),
            "A_at_EF_lowT": round(a_low, 5),
            "A_at_EF_highT": round(a_high, 5),
            "A_at_EF_ratio_high_over_low": round(a_high / max(a_low, 1e-12), 4),
            "T_half_coherence_K": round(t_half, 2) if t_half is not None else None,
            "units": {"T": "K", "A": "meV^-1"},
        }
    return out


def main() -> None:
    out_dir = Path("results/task1")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. CT-QMC
    qmc_features: dict[str, Any] = {}
    for name in list_qmc_cascades():
        points = ("G", "K") if name == "cascade_plot_4" else ("G",)
        for pt in points:
            c = load_qmc_cascade(name, point=pt)
            feats = extract_all_features(c.A, c.w, c.nu, label=c.name)
            feats["qmc_meta"] = c.meta
            qmc_features[c.name] = feats

    qmc_temp_summary = summarize_qmc_temperatures()

    # ------------------------------------------------------------------ 2. Full 86-cascade IPT grid
    index_rows = ch_io.theory_index()
    ipt_grid_rows: list[dict[str, Any]] = []
    key_ipt_names = [
        "th1.04_xi10_eps6",
        "th1.06_xi10_eps6",
        "th1.06_xi10_eps4",
        "th1.06_xi10_eps8",
        "th1.06_xi10_eps10",
    ]
    key_ipt_features: dict[str, Any] = {}
    key_ipt_mu: dict[str, Any] = {}

    for row in index_rows:
        name = row["name"]
        th = ch_io.load_theory(name, mirror=True)
        M_tot = (th.Af + th.Ac).T  # energy-first (n_w, n_nu), matching QMC A_tot
        feats = extract_all_features(M_tot, th.w, th.nu, label=name)

        # Also extract chemical-potential features from non-mirrored nu >= 0
        nu_exact = np.asarray(th.meta["nu_exact"], dtype=float)
        mu_meV = np.asarray(th.meta["mu"], dtype=float)
        hartree_V = float(th.meta["params"]["thf"]["V"])
        mu_f = extract_mu_features(nu_exact, mu_meV, hartree_slope_meV_per_nu=hartree_V)

        if name in key_ipt_names:
            key_ipt_features[name] = feats
            key_ipt_mu[name] = mu_f

        dh = feats["branches"]["hubbard_splitting"]
        ipt_grid_rows.append(
            {
                "name": name,
                "theta_deg": row["theta"],
                "eps": row["eps"],
                "w0w1": row["w0w1"],
                "xi_nm": row["xi_nm"],
                "T_K": row["T_K"],
                "U1_meV": round(float(th.meta["params"]["interaction"]["U1"]), 3),
                "V_hartree_meV": round(hartree_V, 3),
                "pinned_fraction": feats["pinned"]["pinned_fraction"],
                "n_pinned_windows": feats["pinned"]["n_windows"],
                "mean_inner_window_width_nu": feats["pinned"]["mean_inner_window_width_nu"],
                "mean_inner_window_width_interp_nu": feats["pinned"]["mean_inner_window_width_interp_nu"],
                "mean_outward_depin_offset_nu": feats["resets"]["mean_outward_depin_offset_nu"],
                "mean_outward_repin_offset_nu": feats["resets"]["mean_outward_repin_offset_nu"],
                "mean_unpinned_zone_width_nu": feats["resets"]["mean_unpinned_zone_width_nu"],
                "mean_inner_branch_max_meV": feats["branches"]["mean_inner_branch_max_meV"],
                "Delta_H_nu0_meV": dh.get("0", {}).get("Delta_H_meV"),
                "Delta_H_nu1_meV": dh.get("1", {}).get("Delta_H_meV"),
                "Delta_H_nu2_meV": dh.get("2", {}).get("Delta_H_meV"),
                "Delta_H_nu3_meV": dh.get("3", {}).get("Delta_H_meV"),
                "mean_Delta_H_meV": feats["branches"]["mean_Delta_H_meV"],
                "mu_span_0_to_3p8_meV": mu_f["mu_span_meV"],
                "mu_corr_span_meV": mu_f["hartree_subtracted"]["mu_corr_span_meV"],
                "mu_sawtooth_rms_meV": mu_f["sawtooth_rms_meV"],
                "dmu_dnu_max_meV_per_nu": round(mu_f["dmu_dnu_features"]["max_value"], 3),
                "dmu_corr_neg_frac": mu_f["hartree_subtracted"]["dmu_corr_dnu_features"]["negative_fraction"],
            }
        )

    csv_path = out_dir / "ipt_grid_features.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ipt_grid_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ipt_grid_rows)

    # ------------------------------------------------------------------ 3. IPT vs CT-QMC Bias Table
    bias_table = compute_ipt_vs_qmc_bias(
        qmc_features["cascade_plot_2"],
        {k: key_ipt_features[k] for k in key_ipt_names if k in key_ipt_features},
    )
    bias_path = out_dir / "ipt_vs_qmc_bias.json"
    bias_path.write_text(json.dumps(bias_table, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ 4. Real Experiments (BLINDED)
    exp_spectral_features: dict[str, Any] = {}

    # 1D gate-calibrated STM maps
    stm_panels = [
        ("wong2020", "fig1c_low_res"),
        ("wong2020", "fig1c_high_res"),
        ("wong2020", "fig3a"),
        ("wong2020", "fig3b"),
        ("oh2021", "fig1c"),
        ("choi2021natphys", "fig4a"),
    ]
    for ds, panel in stm_panels:
        exp = load_experiment_blind(ds, panel)
        nu = ch_io.gate_to_nu(exp["gate"], exp["panel_meta"])
        M_r, E_r, nu_r = restrict_nu(exp["didv"], exp["bias"], nu, nu_limit=4.0)
        key = f"{ds}/{panel}"
        feats = extract_all_features(M_r, E_r, nu_r, label=key)
        feats["units_raw"] = exp["panel_meta"].get("units", {})
        exp_spectral_features[key] = feats

    # 2D bias-sheared STM/QTM maps (de-sheared via exact nu_2d)
    for ds, panel in [
        ("zhang2026", "fig1b"),
        ("xiao2026", "fig4a"),
        ("xiao2026", "fig4b"),
    ]:
        exp = load_experiment_blind(ds, panel)
        M_reg, E_reg, nu_reg = deshear_nu_2d_map(
            exp["didv"], exp["bias"], exp["nu_2d"], emax=65.0, nu_limit=4.0, dnu=0.05
        )
        key = f"{ds}/{panel}"
        feats = extract_all_features(M_reg, E_reg, nu_reg, label=key)
        feats["desheared_from_nu_2d"] = True
        feats["units_raw"] = exp["panel_meta"].get("units", {})
        exp_spectral_features[key] = feats

    # Chemical potential mu(nu) & inverse compressibility dmu/dn(nu) experiments
    exp_mu_comp: dict[str, Any] = {}
    for panel in ("mu_0p98deg", "mu_1p13deg"):
        exp = load_experiment_blind("xiao2026", panel)
        exp_mu_comp[f"xiao2026/{panel}"] = extract_mu_features(exp["nu"], exp["mu_meV"])

    # zhang2026 fig2c_mu (lowest T and highest T, plus ~11.5K closest to QMC/IPT)
    z_mu = load_experiment_blind("zhang2026", "fig2c_mu")
    T_mu = z_mu["T_K"]
    for tag, idx in [
        ("T_min", 0),
        ("T_near_11p6K", int(np.argmin(np.abs(T_mu - 11.6)))),
        ("T_max", len(T_mu) - 1),
    ]:
        f_zm = extract_mu_features(z_mu["nu"], z_mu["mu_meV"][idx])
        f_zm["T_K"] = round(float(T_mu[idx]), 2)
        exp_mu_comp[f"zhang2026/fig2c_mu@{tag}"] = f_zm

    # zhang2026 fig2b_dmu_dn (unit: 1e-12 meV cm^2)
    z_comp = load_experiment_blind("zhang2026", "fig2b_dmu_dn")
    T_c = z_comp["T_K"]
    for tag, idx in [
        ("T_min", 0),
        ("T_near_11p6K", int(np.argmin(np.abs(T_c - 11.6)))),
    ]:
        f_zc = extract_compressibility_features(
            z_comp["nu"], z_comp["dmu_dn"][idx], unit="1e-12 meV cm^2"
        )
        f_zc["T_K"] = round(float(T_c[idx]), 2)
        exp_mu_comp[f"zhang2026/fig2b_dmu_dn@{tag}"] = f_zc

    # yu2022 fig1c (unit: meV cm^2)
    y_comp = load_experiment_blind("yu2022", "fig1c")
    exp_mu_comp["yu2022/fig1c"] = extract_compressibility_features(
        y_comp["nu"], y_comp["dmu_dn"], unit="meV cm^2"
    )

    # ------------------------------------------------------------------ 5. IPT Scaling Summary
    # Compute correlation of IPT observables with theta, eps, w0w1 across all 86 cascades
    thetas = np.array([r["theta_deg"] for r in ipt_grid_rows], dtype=float)
    epss = np.array([r["eps"] for r in ipt_grid_rows], dtype=float)
    w0w1s = np.array([r["w0w1"] for r in ipt_grid_rows], dtype=float)

    def _corr(x: np.ndarray, key: str) -> float | None:
        y = np.array([np.nan if r[key] is None else float(r[key]) for r in ipt_grid_rows])
        m = np.isfinite(x) & np.isfinite(y)
        if np.sum(m) < 3 or np.std(y[m]) < 1e-12:
            return None
        return round(float(np.corrcoef(x[m], y[m])[0, 1]), 4)

    scaling_correlations = {}
    for metric in (
        "pinned_fraction",
        "mean_inner_window_width_interp_nu",
        "mean_outward_depin_offset_nu",
        "mean_unpinned_zone_width_nu",
        "mean_inner_branch_max_meV",
        "Delta_H_nu0_meV",
        "mean_Delta_H_meV",
        "mu_corr_span_meV",
        "mu_sawtooth_rms_meV",
    ):
        scaling_correlations[metric] = {
            "corr_theta": _corr(thetas, metric),
            "corr_eps": _corr(epss, metric),
            "corr_w0w1": _corr(w0w1s, metric),
        }

    # ------------------------------------------------------------------ 6. Save Unified Summary
    summary = {
        "scientific_blindness": "twist_angle_deg was NEVER read, logged, or used for any experimental dataset.",
        "units": {
            "energy": "meV",
            "filling": "nu (electrons per moire unit cell)",
            "slope": "meV/nu",
            "temperature": "K",
        },
        "qmc_cascades": qmc_features,
        "qmc_temperatures": qmc_temp_summary,
        "ipt_key_references": key_ipt_features,
        "ipt_key_mu": key_ipt_mu,
        "ipt_grid_n_cascades": len(ipt_grid_rows),
        "ipt_scaling_correlations": scaling_correlations,
        "ipt_vs_qmc_bias": bias_table,
        "experiments_spectral": exp_spectral_features,
        "experiments_mu_compressibility": exp_mu_comp,
    }
    summary_path = out_dir / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ 7. Concise Quantitative Printout
    print("=== TASK 1: CT-QMC CASCADES ===")
    for name, f in qmc_features.items():
        print(
            f"  {name:16s} | T={f['qmc_meta']['T_K']:4.1f}K strain={f['qmc_meta']['strain_pct']:4.2f}% | "
            f"pin_frac={f['pinned']['pinned_fraction']:.3f} inner_w={f['pinned']['mean_inner_window_width_interp_nu']:.3f} nu | "
            f"depin={str(f['resets']['mean_outward_depin_offset_nu']):>8s} repin={str(f['resets']['mean_outward_repin_offset_nu']):>7s} | "
            f"E_branch={str(f['branches']['mean_inner_branch_max_meV']):>6s} meV | "
            f"Delta_H(0)={str(f['branches']['hubbard_splitting'].get('0', {}).get('Delta_H_meV')):>6s} meV | "
            f"PH_r={str(f['particle_hole']['map_pearson_r']):>7s}"
        )

    print("\n=== TASK 1: IPT vs CT-QMC (cascade_plot_2) BIAS ===")
    for name, comp in bias_table["comparisons"].items():
        s = comp["summary"]
        print(
            f"  {name:18s} | d_pfrac={s['delta_pinned_fraction']:+.3f} | "
            f"d_w_disc={s['mean_delta_pinned_width_nu']:+.3f} nu d_w_interp={s['mean_delta_pinned_width_interp_nu']:+.3f} nu | "
            f"d_depin={s['mean_delta_outward_depin_nu']:+.3f} nu d_repin={s['mean_delta_outward_repin_nu']:+.3f} nu | "
            f"E_branch_ratio={s['branch_energy_ratio_mean']:.2f}x | Delta_H(0)_ratio={s['Delta_H_cnp_ratio']:.2f}x"
        )

    print("\n=== TASK 1: REAL EXPERIMENTS (SPECTRAL, BLINDED) ===")
    for key, f in exp_spectral_features.items():
        print(
            f"  {key:28s} | nu=[{f['grid']['nu_range'][0]:+5.2f},{f['grid']['nu_range'][1]:+5.2f}] | "
            f"pin_frac={f['pinned']['pinned_fraction']:.3f} | "
            f"E_branch={str(f['branches']['mean_inner_branch_max_meV']):>6s} meV | "
            f"Delta_H(0)={str(f['branches']['hubbard_splitting'].get('0', {}).get('Delta_H_meV')):>6s} meV | "
            f"PH_r={str(f['particle_hole']['map_pearson_r']):>7s} PH_rms={str(f['particle_hole']['ridge_rms_diff_meV']):>6s} meV"
        )

    print("\n=== TASK 1: MU & COMPRESSIBILITY ===")
    for key, f in key_ipt_mu.items():
        hc = f["hartree_subtracted"]
        print(
            f"  IPT {key:18s} | mu_span={f['mu_span_meV']:6.1f} meV (corr={hc['mu_corr_span_meV']:5.1f} meV) | "
            f"sawtooth_rms={f['sawtooth_rms_meV']:5.2f} meV | neg_comp_corr={hc['dmu_corr_dnu_features']['negative_fraction']:.2f}"
        )
    for key, f in exp_mu_comp.items():
        if "mu_span_meV" in f:
            print(
                f"  EXP {key:28s} | mu_span={f['mu_span_meV']:6.1f} meV | "
                f"sawtooth_rms={f['sawtooth_rms_meV']:5.2f} meV | neg_comp={f['dmu_dnu_features']['negative_fraction']:.2f}"
            )
        else:
            print(
                f"  EXP {key:28s} | neg_comp={f['negative_fraction']:.2f} | n_peaks={f['n_peaks']} | unit={f['units']['dmu_dn']}"
            )

    print(f"\nSaved: {summary_path}, {csv_path}, {bias_path} ({len(ipt_grid_rows)} IPT cascades)")


if __name__ == "__main__":
    main()
