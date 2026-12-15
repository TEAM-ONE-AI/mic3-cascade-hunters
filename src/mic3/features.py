"""Physics-grounded cascade and compressibility feature extraction.

All 2D spectral map functions operate identically on ``(M, E, nu)`` where:
- ``M`` has shape ``(n_E, n_nu)`` (energy-first convention)
- ``E`` has shape ``(n_E,)`` in meV (or mV for STM bias)
- ``nu`` has shape ``(n_nu,)`` in electrons per moire unit cell

Supports both uniform and non-uniform energy/filling grids (e.g. CT-QMC
``cascade_plot_1`` and ``cascade_plot_5``, IPT, and real STM/QTM maps).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_prominences


def _ensure_ascending(
    M: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Ensure energy axis E (and optional filling axis nu) are sorted ascending."""
    M_arr = np.asarray(M, dtype=float)
    E_arr = np.asarray(E, dtype=float)
    if M_arr.ndim != 2 or M_arr.shape[0] != len(E_arr):
        raise ValueError(f"Expected M shape (len(E), n_nu), got M={M_arr.shape}, len(E)={len(E_arr)}")
    if len(E_arr) > 1 and np.any(np.diff(E_arr) < 0):
        idx_e = np.argsort(E_arr, kind="mergesort")
        E_arr = E_arr[idx_e]
        M_arr = M_arr[idx_e, :]
    if nu is not None:
        nu_arr = np.asarray(nu, dtype=float)
        if M_arr.shape[1] != len(nu_arr):
            raise ValueError(f"Expected M shape (n_E, len(nu)), got M={M_arr.shape}, len(nu)={len(nu_arr)}")
        if len(nu_arr) > 1 and np.any(np.diff(nu_arr) < 0):
            idx_n = np.argsort(nu_arr, kind="mergesort")
            nu_arr = nu_arr[idx_n]
            M_arr = M_arr[:, idx_n]
        return M_arr, E_arr, nu_arr
    return M_arr, E_arr, None


def _gaussian_smooth_energy(M: np.ndarray, E: np.ndarray, smooth_mev: float) -> np.ndarray:
    """Apply Gaussian smoothing along axis 0 (energy), supporting non-uniform E grids."""
    if smooth_mev <= 0.0 or len(E) < 3:
        return M.copy()
    dE = np.diff(E)
    if np.allclose(dE, dE[0], rtol=1e-2, atol=1e-5) and dE[0] > 0:
        sigma_px = max(float(smooth_mev) / float(dE[0]), 1e-3)
        return gaussian_filter1d(M, sigma=sigma_px, axis=0, mode="nearest")

    # Exact trapezoidal-weighted Gaussian kernel for non-uniform energy grids
    weights = np.empty_like(E)
    weights[0] = 0.5 * (E[1] - E[0])
    weights[-1] = 0.5 * (E[-1] - E[-2])
    weights[1:-1] = 0.5 * (E[2:] - E[:-2])
    weights = np.maximum(weights, 1e-12)

    diff = (E[:, None] - E[None, :]) / float(smooth_mev)
    K = np.exp(-0.5 * diff * diff) * weights[None, :]
    row_sum = np.sum(K, axis=1, keepdims=True)
    K = K / np.maximum(row_sum, 1e-12)
    return K @ M


def _column_weights(nu: np.ndarray) -> np.ndarray:
    """Trapezoidal cell width associated with each filling column (sum == nu[-1] - nu[0])."""
    n = len(nu)
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([1.0], dtype=float)
    w = np.empty(n, dtype=float)
    w[0] = 0.5 * (nu[1] - nu[0])
    w[-1] = 0.5 * (nu[-1] - nu[-2])
    if n > 2:
        w[1:-1] = 0.5 * (nu[2:] - nu[:-2])
    return np.maximum(w, 0.0)


def _parabolic_peak_energy(E: np.ndarray, y: np.ndarray, idx: int) -> float:
    """Sub-pixel parabolic peak energy through (E[idx-1], E[idx], E[idx+1]) for arbitrary spacing."""
    if idx <= 0 or idx >= len(E) - 1:
        return float(E[idx])
    x0, x1, x2 = float(E[idx - 1]), float(E[idx]), float(E[idx + 1])
    y0, y1, y2 = float(y[idx - 1]), float(y[idx]), float(y[idx + 1])
    if not (y1 >= y0 and y1 >= y2):
        return x1
    # Shift coordinates relative to x1 for numerical stability
    dx0 = x0 - x1
    dx2 = x2 - x1
    denom = dx0 * dx2 * (dx0 - dx2)
    if abs(denom) < 1e-15:
        return x1
    a = (dx2 * (y0 - y1) - dx0 * (y2 - y1)) / denom
    b = (dx0 * dx0 * (y2 - y1) - dx2 * dx2 * (y0 - y1)) / denom
    if a >= -1e-15:
        return x1
    dx_peak = -b / (2.0 * a)
    dx_peak = float(np.clip(dx_peak, dx0, dx2))
    return x1 + dx_peak


def preprocess_map(
    M: np.ndarray,
    E: np.ndarray,
    *,
    emax: float = 65.0,
    smooth_mev: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess a spectral map M(E, nu) for robust feature extraction.

    Steps:
    1. Sort energy axis ascending and restrict to ``|E| <= emax``.
    2. Replace non-finite values with 0 and clip negative noise to 0.
    3. Apply Gaussian smoothing in energy (``smooth_mev`` meV), supporting
       both uniform and non-uniform grids.
    4. Robust per-column normalization to ``[0, 1]`` using 5th-percentile
       baseline and smoothed column peak height.

    Returns
    -------
    (M_proc, E_sel)
        Preprocessed map shaped ``(len(E_sel), n_nu)`` and selected energy grid in meV.
    """
    M_arr, E_arr, _ = _ensure_ascending(M, E)
    emax_eff = min(float(emax), float(np.max(np.abs(E_arr))))
    sel = np.abs(E_arr) <= emax_eff + 1e-9
    if np.sum(sel) < 3:
        sel = np.ones(len(E_arr), dtype=bool)
    E_sel = E_arr[sel]
    M_sel = np.where(np.isfinite(M_arr[sel]), M_arr[sel], 0.0)
    M_sel = np.clip(M_sel, 0.0, None)

    M_smooth = _gaussian_smooth_energy(M_sel, E_sel, smooth_mev)

    # Robust per-column normalization
    baseline = np.percentile(M_smooth, 5.0, axis=0, keepdims=True)
    M_shifted = np.clip(M_smooth - baseline, 0.0, None)
    peak = np.max(M_shifted, axis=0, keepdims=True)
    # Fallback to raw max if column is nearly constant
    scale = np.where(peak > 1e-12, peak, np.maximum(np.max(M_smooth, axis=0, keepdims=True), 1e-12))
    M_norm = M_shifted / scale
    return M_norm, E_sel


def extract_ridge(
    M: np.ndarray,
    E: np.ndarray,
    *,
    emax: float = 60.0,
    smooth_mev: float = 1.5,
    min_prominence: float = 0.02,
    secondary_sep_mev: float = 4.0,
) -> dict[str, Any]:
    """Extract sub-pixel primary ridge energy, prominence/contrast, and secondary peak.

    Prefers interior local maxima over monotonic remote-band boundary slopes
    at ``+-emax`` so real STM maps with rising backgrounds do not pin to the
    bias window edges.
    """
    M_proc, E_sel = preprocess_map(M, E, emax=emax, smooth_mev=smooth_mev)
    n_nu = M_proc.shape[1]

    E_ridge = np.empty(n_nu, dtype=float)
    prominence = np.empty(n_nu, dtype=float)
    contrast = np.empty(n_nu, dtype=float)
    E_secondary = np.full(n_nu, np.nan, dtype=float)
    secondary_height = np.full(n_nu, np.nan, dtype=float)

    sep_mev = max(float(secondary_sep_mev), 2.0 * float(smooth_mev))

    for j in range(n_nu):
        col = M_proc[:, j]
        peaks, props = find_peaks(col, prominence=min_prominence)
        if len(peaks) > 0:
            order = np.argsort(col[peaks])[::-1]
            best_pos = int(order[0])
            best_idx = int(peaks[best_pos])
            best_prom = float(props["prominences"][best_pos])
        else:
            best_idx = int(np.argmax(col))
            best_prom = float(col[best_idx] - np.median(col))

        e_primary = _parabolic_peak_energy(E_sel, col, best_idx)
        E_ridge[j] = e_primary
        prominence[j] = best_prom

        med = float(np.median(col))
        y_pk = float(col[best_idx])
        contrast[j] = (y_pk - med) / (y_pk + med + 1e-12)

        # Secondary distinct peak (e.g. opposite Hubbard band or split van Hove peak)
        if len(peaks) > 1:
            for pos in order[1:]:
                p_idx = int(peaks[pos])
                if float(props["prominences"][pos]) < max(0.05, min_prominence):
                    continue
                e_sec = _parabolic_peak_energy(E_sel, col, p_idx)
                if abs(e_sec - e_primary) >= sep_mev:
                    E_secondary[j] = e_sec
                    secondary_height[j] = float(col[p_idx])
                    break

    return {
        "E_ridge": E_ridge,
        "prominence": prominence,
        "contrast": contrast,
        "E_secondary": E_secondary,
        "secondary_height": secondary_height,
        "E_grid": E_sel,
        "units": {"E_ridge": "meV", "E_secondary": "meV", "prominence": "normalized", "contrast": "dimensionless"},
    }


def extract_pinned_windows(
    M: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    *,
    tol_mev: float = 4.0,
    emax: float = 60.0,
    smooth_mev: float = 1.5,
) -> dict[str, Any]:
    """Identify pinned columns (``|E_ridge| <= tol_mev``) and contiguous pinned windows."""
    M_arr, E_arr, nu_arr = _ensure_ascending(M, E, nu)
    assert nu_arr is not None
    ridge_res = extract_ridge(M_arr, E_arr, emax=emax, smooth_mev=smooth_mev)
    E_ridge = ridge_res["E_ridge"]
    pinned_mask = np.abs(E_ridge) <= float(tol_mev)
    col_w = _column_weights(nu_arr)
    total_span = float(np.sum(col_w))

    # Build contiguous index runs where pinned_mask is True
    runs: list[tuple[int, int]] = []
    start_i: int | None = None
    for i, flag in enumerate(pinned_mask):
        if flag and start_i is None:
            start_i = i
        elif not flag and start_i is not None:
            runs.append((start_i, i - 1))
            start_i = None
    if start_i is not None:
        runs.append((start_i, len(nu_arr) - 1))

    windows: list[dict[str, Any]] = []
    sector_map: dict[str, dict[str, Any]] = {}
    for i0, i1 in runs:
        nu_start = float(nu_arr[i0])
        nu_end = float(nu_arr[i1])
        width = float(nu_end - nu_start)
        width_cont = float(np.sum(col_w[i0 : i1 + 1]))
        # Continuous boundary crossing estimate via linear interpolation at run edges
        left_edge = nu_start
        if i0 > 0:
            e_in, e_out = abs(float(E_ridge[i0])), abs(float(E_ridge[i0 - 1]))
            if e_out > e_in:
                frac = (float(tol_mev) - e_in) / (e_out - e_in)
                left_edge = nu_start - float(np.clip(frac, 0.0, 1.0)) * (nu_start - float(nu_arr[i0 - 1]))
        right_edge = nu_end
        if i1 < len(nu_arr) - 1:
            e_in, e_out = abs(float(E_ridge[i1])), abs(float(E_ridge[i1 + 1]))
            if e_out > e_in:
                frac = (float(tol_mev) - e_in) / (e_out - e_in)
                right_edge = nu_end + float(np.clip(frac, 0.0, 1.0)) * (float(nu_arr[i1 + 1]) - nu_end)
        width_interp = float(right_edge - left_edge)

        w_slice = col_w[i0 : i1 + 1]
        if float(np.sum(w_slice)) > 0:
            centroid = float(np.sum(nu_arr[i0 : i1 + 1] * w_slice) / np.sum(w_slice))
        else:
            centroid = 0.5 * (nu_start + nu_end)

        k_sec = int(np.floor(centroid))
        sector_label = f"({k_sec},{k_sec + 1})"
        win_entry = {
            "sector": sector_label,
            "sector_k": k_sec,
            "nu_start": round(nu_start, 5),
            "nu_end": round(nu_end, 5),
            "width": round(width, 5),
            "width_cell": round(width_cont, 5),
            "width_interp": round(width_interp, 5),
            "nu_start_interp": round(left_edge, 5),
            "nu_end_interp": round(right_edge, 5),
            "centroid": round(centroid, 5),
            "n_cols": int(i1 - i0 + 1),
        }
        windows.append(win_entry)

        # Keep the widest window per integer sector for clean sector-by-sector comparison
        prev = sector_map.get(sector_label)
        if prev is None or win_entry["width_interp"] > prev["width_interp"]:
            sector_map[sector_label] = win_entry

    pinned_fraction_cols = float(np.mean(pinned_mask)) if len(pinned_mask) else 0.0
    pinned_fraction = float(np.sum(col_w[pinned_mask]) / total_span) if total_span > 0 else pinned_fraction_cols
    mean_width = float(np.mean([w["width"] for w in windows])) if windows else 0.0
    mean_width_interp = float(np.mean([w["width_interp"] for w in windows])) if windows else 0.0

    # Inner cascade sectors (-3,-2), (-2,-1), (-1,0), (0,1), (1,2), (2,3)
    inner_keys = [f"({k},{k + 1})" for k in (-3, -2, -1, 0, 1, 2)]
    inner_wins = [sector_map[k] for k in inner_keys if k in sector_map]
    mean_inner_width = float(np.mean([w["width"] for w in inner_wins])) if inner_wins else 0.0
    mean_inner_width_interp = float(np.mean([w["width_interp"] for w in inner_wins])) if inner_wins else 0.0

    return {
        "pinned_mask": pinned_mask,
        "windows": windows,
        "by_sector": sector_map,
        "n_windows": len(windows),
        "pinned_fraction": pinned_fraction,
        "pinned_fraction_cols": pinned_fraction_cols,
        "mean_window_width": mean_width,
        "mean_window_width_interp": mean_width_interp,
        "mean_inner_window_width": mean_inner_width,
        "mean_inner_window_width_interp": mean_inner_width_interp,
        "tol_mev": float(tol_mev),
        "units": {"nu": "electrons_per_moire_cell", "width": "nu", "tol_mev": "meV"},
    }


def extract_resets(
    M: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    *,
    jump_mev: float = 7.0,
    emax: float = 60.0,
    smooth_mev: float = 1.5,
    pin_tol_mev: float = 4.0,
) -> dict[str, Any]:
    """Extract cascade reset jump locations, magnitudes, nearest integer k, and offsets.

    In addition to raw ridge discontinuities (``|dE| > jump_mev``), computes per-integer
    cascade reset transitions (``by_integer``):
    - ``nu_depin``: filling where the approaching pinned window leaves ``E_F`` (reset onset)
    - ``nu_repin``: filling where the ridge jumps back into the next pinned window
    - ``nu_reset``: strongest jump position near integer ``k``
    """
    M_arr, E_arr, nu_arr = _ensure_ascending(M, E, nu)
    assert nu_arr is not None
    ridge_res = extract_ridge(M_arr, E_arr, emax=emax, smooth_mev=smooth_mev)
    E_ridge = ridge_res["E_ridge"]
    pin_res = extract_pinned_windows(
        M_arr, E_arr, nu_arr, tol_mev=pin_tol_mev, emax=emax, smooth_mev=smooth_mev
    )

    dE = np.diff(E_ridge)
    jump_indices = np.where(np.abs(dE) > float(jump_mev))[0]

    resets: list[dict[str, Any]] = []
    for i in jump_indices:
        nu_mid = 0.5 * (float(nu_arr[i]) + float(nu_arr[i + 1]))
        e_before = float(E_ridge[i])
        e_after = float(E_ridge[i + 1])
        jump_val = float(e_after - e_before)
        nearest_k = int(np.round(nu_mid))
        delta_nu = float(nu_mid - nearest_k)

        # Classify transition moving away from charge neutrality
        if nu_mid >= 0.0:
            e_in, e_out = e_before, e_after
        else:
            e_in, e_out = e_after, e_before
        if abs(e_in) > pin_tol_mev + 2.0 and abs(e_out) <= pin_tol_mev + 2.5:
            kind = "repin"
        elif abs(e_in) <= pin_tol_mev + 2.5 and abs(e_out) > pin_tol_mev + 2.0:
            kind = "depin"
        elif e_before * e_after < 0 and abs(e_before) > pin_tol_mev and abs(e_after) > pin_tol_mev:
            kind = "hubbard_flip"
        else:
            kind = "jump"

        resets.append(
            {
                "nu_reset": round(nu_mid, 5),
                "dE_jump_meV": round(jump_val, 4),
                "abs_dE_jump_meV": round(abs(jump_val), 4),
                "E_before_meV": round(e_before, 4),
                "E_after_meV": round(e_after, 4),
                "nearest_k": nearest_k,
                "delta_nu": round(delta_nu, 5),
                "kind": kind,
            }
        )

    # Canonical per-integer reset summary for k in -3..3
    by_integer: dict[str, dict[str, Any]] = {}
    by_sec = pin_res["by_sector"]
    for k in (-3, -2, -1, 0, 1, 2, 3):
        if k < float(nu_arr[0]) + 0.15 or k > float(nu_arr[-1]) - 0.15:
            continue
        near = [r for r in resets if abs(r["nu_reset"] - k) <= 0.55]
        # Prefer repin jumps near k; otherwise strongest jump near k
        repin_near = [r for r in near if r["kind"] == "repin"]
        strongest = max(near, key=lambda r: r["abs_dE_jump_meV"]) if near else None
        repin_pick = max(repin_near, key=lambda r: r["abs_dE_jump_meV"]) if repin_near else None

        # Depinning / repinning edges from adjacent pinned windows
        nu_depin = None
        nu_repin_edge = None
        if k > 0:
            w_prev = by_sec.get(f"({k - 1},{k})")
            w_next = by_sec.get(f"({k},{k + 1})")
            if w_prev is not None:
                nu_depin = w_prev["nu_end_interp"]
            if w_next is not None:
                nu_repin_edge = w_next["nu_start_interp"]
        elif k < 0:
            # Approaching k from neutrality: sector (k, k+1) is closer to 0, (k-1, k) is further
            w_prev = by_sec.get(f"({k},{k + 1})")
            w_next = by_sec.get(f"({k - 1},{k})")
            if w_prev is not None:
                nu_depin = w_prev["nu_start_interp"]
            if w_next is not None:
                nu_repin_edge = w_next["nu_end_interp"]
        else:
            w_pos = by_sec.get("(0,1)")
            w_neg = by_sec.get("(-1,0)")
            if w_pos is not None:
                nu_repin_edge = w_pos["nu_start_interp"]
            if w_neg is not None:
                nu_depin = w_neg["nu_end_interp"]

        unpinned_width = None
        if nu_depin is not None and nu_repin_edge is not None:
            unpinned_width = round(abs(float(nu_repin_edge) - float(nu_depin)), 5)

        entry: dict[str, Any] = {
            "k": k,
            "nu_depin": round(float(nu_depin), 5) if nu_depin is not None else None,
            "delta_nu_depin": round(float(nu_depin) - k, 5) if nu_depin is not None else None,
            "nu_repin_edge": round(float(nu_repin_edge), 5) if nu_repin_edge is not None else None,
            "delta_nu_repin_edge": round(float(nu_repin_edge) - k, 5) if nu_repin_edge is not None else None,
            "unpinned_zone_width": unpinned_width,
            "nu_repin_jump": repin_pick["nu_reset"] if repin_pick is not None else None,
            "delta_nu_repin_jump": repin_pick["delta_nu"] if repin_pick is not None else None,
            "repin_jump_meV": repin_pick["abs_dE_jump_meV"] if repin_pick is not None else None,
            "nu_strongest_jump": strongest["nu_reset"] if strongest is not None else None,
            "strongest_jump_meV": strongest["abs_dE_jump_meV"] if strongest is not None else None,
        }
        by_integer[str(k)] = entry

    # Signed outward offsets for nonzero integers (negative = earlier before |k|, positive = after |k|)
    outward_depin = []
    outward_repin = []
    unpinned_widths = []
    for k_str, entry in by_integer.items():
        k_val = int(k_str)
        if k_val == 0:
            continue
        sgn = 1.0 if k_val > 0 else -1.0
        if entry["delta_nu_depin"] is not None:
            outward_depin.append(sgn * entry["delta_nu_depin"])
        if entry["delta_nu_repin_edge"] is not None:
            outward_repin.append(sgn * entry["delta_nu_repin_edge"])
        if entry["unpinned_zone_width"] is not None:
            unpinned_widths.append(entry["unpinned_zone_width"])

    return {
        "resets": resets,
        "n_resets": len(resets),
        "by_integer": by_integer,
        "mean_outward_depin_offset_nu": float(np.mean(outward_depin)) if outward_depin else None,
        "mean_outward_repin_offset_nu": float(np.mean(outward_repin)) if outward_repin else None,
        "mean_unpinned_zone_width_nu": float(np.mean(unpinned_widths)) if unpinned_widths else None,
        "jump_mev_threshold": float(jump_mev),
        "units": {"nu": "electrons_per_moire_cell", "dE_jump": "meV"},
    }


def extract_branch_energies(
    M: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    *,
    emax: float = 65.0,
    smooth_mev: float = 1.5,
) -> dict[str, Any]:
    """Extract per-sector branch energies/slopes and integer-filling Hubbard splittings.

    For each sector ``(k, k+1)``:
    - ``E_max_abs_meV``: maximum ``|E_ridge(nu)|`` inside the sector
    - ``E_post_reset_meV``: ridge energy near the outer branch extremum (signed)
    - ``slope_meV_per_nu``: linear slope ``dE_ridge/dnu`` inside the sector's dominant smooth branch

    For each integer filling ``k in (-3, -2, -1, 0, 1, 2, 3)``:
    - ``Delta_H(k)``: splitting ``E_upper - E_lower`` (meV) between the strongest positive-energy
      (``E > 2 meV``) and negative-energy (``E < -2 meV``) spectral peaks near ``nu = k``;
      ``0.0`` if the spectrum at ``nu = k`` is unsplit with a single peak at ``E_F``.
    """
    M_arr, E_arr, nu_arr = _ensure_ascending(M, E, nu)
    assert nu_arr is not None
    M_proc, E_sel = preprocess_map(M_arr, E_arr, emax=emax, smooth_mev=smooth_mev)
    ridge_res = extract_ridge(M_arr, E_arr, emax=emax, smooth_mev=smooth_mev)
    E_ridge = ridge_res["E_ridge"]

    sectors: dict[str, dict[str, Any]] = {}
    for k in range(-4, 4):
        mask = (nu_arr >= k) & (nu_arr <= k + 1)
        if np.sum(mask) < 3:
            continue
        nu_s = nu_arr[mask]
        e_s = E_ridge[mask]
        idx_max = int(np.argmax(np.abs(e_s)))
        e_max_abs = float(np.abs(e_s[idx_max]))
        e_max_signed = float(e_s[idx_max])

        # Post-reset branch energy: peak excursion in the 0.35-nu window immediately past the inner integer
        if k >= 0:
            post_mask = (nu_s >= k + 0.05) & (nu_s <= k + 0.45)
        else:
            post_mask = (nu_s >= k + 0.55) & (nu_s <= k + 0.95)
        if np.any(post_mask):
            e_post_arr = e_s[post_mask]
            e_post = float(e_post_arr[int(np.argmax(np.abs(e_post_arr)))])
        else:
            e_post = e_max_signed

        # Robust branch slope dE/dnu over the continuous interior segment (excluding >7 meV jumps)
        jumps = np.where(np.abs(np.diff(e_s)) > 7.0)[0]
        bounds = [-1] + list(jumps) + [len(e_s) - 1]
        best_seg = max(
            ((bounds[i] + 1, bounds[i + 1] + 1) for i in range(len(bounds) - 1)),
            key=lambda ab: ab[1] - ab[0],
        )
        nu_seg = nu_s[best_seg[0] : best_seg[1]]
        e_seg = e_s[best_seg[0] : best_seg[1]]
        if len(nu_seg) >= 2 and (nu_seg[-1] - nu_seg[0]) > 1e-4:
            slope = float(np.polyfit(nu_seg, e_seg, 1)[0])
        else:
            slope = float("nan")

        # Also compute pinned-core slope (within |E_ridge| <= 6 meV)
        core = np.abs(e_s) <= 6.0
        if np.sum(core) >= 2 and (nu_s[core][-1] - nu_s[core][0]) > 1e-4:
            core_slope = float(np.polyfit(nu_s[core], e_s[core], 1)[0])
        else:
            core_slope = None

        sectors[f"({k},{k + 1})"] = {
            "E_max_abs_meV": round(e_max_abs, 4),
            "E_max_signed_meV": round(e_max_signed, 4),
            "E_post_reset_meV": round(e_post, 4),
            "E_median_abs_meV": round(float(np.median(np.abs(e_s))), 4),
            "slope_meV_per_nu": round(slope, 4) if np.isfinite(slope) else None,
            "pinned_slope_meV_per_nu": round(core_slope, 4) if core_slope is not None else None,
            "n_cols": int(np.sum(mask)),
        }

    # Integer-filling Hubbard splitting Delta_H(k) at nu = 0, +-1, +-2, +-3
    hubbard: dict[str, dict[str, Any]] = {}
    for k in (-3, -2, -1, 0, 1, 2, 3):
        if k < float(nu_arr[0]) - 0.05 or k > float(nu_arr[-1]) + 0.05:
            continue
        near_cols = np.abs(nu_arr - k) <= 0.08
        if not np.any(near_cols):
            j_closest = int(np.argmin(np.abs(nu_arr - k)))
            if abs(float(nu_arr[j_closest]) - k) > 0.15:
                continue
            spec = M_proc[:, j_closest]
            nu_used = float(nu_arr[j_closest])
        else:
            spec = np.mean(M_proc[:, near_cols], axis=1)
            nu_used = float(np.mean(nu_arr[near_cols]))

        peaks, props = find_peaks(spec, prominence=0.03)
        if len(peaks) == 0:
            hubbard[str(k)] = {
                "nu_eval": round(nu_used, 4),
                "Delta_H_meV": None,
                "E_lower_meV": None,
                "E_upper_meV": None,
            }
            continue

        peak_E = np.array([_parabolic_peak_energy(E_sel, spec, int(p)) for p in peaks])
        peak_H = spec[peaks]

        pos_mask = peak_E > 2.5
        neg_mask = peak_E < -2.5
        e_upper = float(peak_E[pos_mask][int(np.argmax(peak_H[pos_mask]))]) if np.any(pos_mask) else None
        e_lower = float(peak_E[neg_mask][int(np.argmax(peak_H[neg_mask]))]) if np.any(neg_mask) else None

        if e_upper is not None and e_lower is not None:
            delta_h = float(e_upper - e_lower)
        else:
            # Single dominant peak near E_F -> unsplit (Delta_H = 0)
            best_e = float(peak_E[int(np.argmax(peak_H))])
            delta_h = 0.0 if abs(best_e) <= 4.0 else None

        hubbard[str(k)] = {
            "nu_eval": round(nu_used, 4),
            "Delta_H_meV": round(delta_h, 4) if delta_h is not None else None,
            "E_lower_meV": round(e_lower, 4) if e_lower is not None else None,
            "E_upper_meV": round(e_upper, 4) if e_upper is not None else None,
        }

    inner_secs = [sectors[f"({k},{k + 1})"] for k in (-3, -2, -1, 0, 1, 2) if f"({k},{k + 1})" in sectors]
    all_secs = list(sectors.values())
    mean_branch_max = float(np.mean([s["E_max_abs_meV"] for s in all_secs])) if all_secs else None
    mean_inner_branch_max = float(np.mean([s["E_max_abs_meV"] for s in inner_secs])) if inner_secs else None
    valid_dh = [v["Delta_H_meV"] for v in hubbard.values() if v["Delta_H_meV"] is not None]
    mean_delta_h = float(np.mean(valid_dh)) if valid_dh else None

    return {
        "sectors": sectors,
        "hubbard_splitting": hubbard,
        "mean_branch_max_meV": round(mean_branch_max, 4) if mean_branch_max is not None else None,
        "mean_inner_branch_max_meV": round(mean_inner_branch_max, 4) if mean_inner_branch_max is not None else None,
        "mean_Delta_H_meV": round(mean_delta_h, 4) if mean_delta_h is not None else None,
        "units": {"energy": "meV", "slope": "meV/nu"},
    }


def particle_hole_asymmetry(
    M: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    *,
    emax: float = 60.0,
    smooth_mev: float = 1.5,
) -> dict[str, Any]:
    """Quantify particle-hole asymmetry between M(E, nu) and its mirror M(-E, -nu)."""
    M_arr, E_arr, nu_arr = _ensure_ascending(M, E, nu)
    assert nu_arr is not None
    M_proc, E_sel = preprocess_map(M_arr, E_arr, emax=emax, smooth_mev=smooth_mev)
    ridge_res = extract_ridge(M_arr, E_arr, emax=emax, smooth_mev=smooth_mev)
    E_ridge = ridge_res["E_ridge"]

    e_sym = min(-float(E_sel[0]), float(E_sel[-1]))
    nu_sym = min(-float(nu_arr[0]), float(nu_arr[-1]))
    if e_sym < 10.0 or nu_sym < 0.5:
        return {
            "has_symmetric_overlap": False,
            "nu_sym_max": round(max(nu_sym, 0.0), 4),
            "map_pearson_r": None,
            "map_l2_asymmetry": None,
            "ridge_rms_diff_meV": None,
            "ridge_mean_offset_meV": None,
            "units": {"ridge_rms_diff_meV": "meV", "ridge_mean_offset_meV": "meV"},
        }

    # Resample onto a symmetric grid (E_g, nu_g)
    n_e = min(max(len(E_sel), 61), 241)
    if n_e % 2 == 0:
        n_e += 1
    n_n = min(max(len(nu_arr), 41), 161)
    if n_n % 2 == 0:
        n_n += 1
    E_g = np.linspace(-e_sym, e_sym, n_e)
    nu_g = np.linspace(-nu_sym, nu_sym, n_n)

    # Bilinear interpolation: first along E, then along nu
    M_e = np.empty((n_e, len(nu_arr)), dtype=float)
    for j in range(len(nu_arr)):
        M_e[:, j] = np.interp(E_g, E_sel, M_proc[:, j])
    M_g = np.empty((n_e, n_n), dtype=float)
    for i in range(n_e):
        M_g[i, :] = np.interp(nu_g, nu_arr, M_e[i, :])

    M_ph = M_g[::-1, ::-1]
    a = M_g.ravel()
    b = M_ph.ravel()
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    pearson_r = float(np.dot(a0, b0) / denom) if denom > 1e-12 else 1.0
    l2_asym = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))

    r_pos = np.interp(nu_g, nu_arr, E_ridge)
    r_mirror = -r_pos[::-1]  # Under exact PH symmetry, E_ridge(-nu) == -E_ridge(nu)
    # Exclude |nu| <= 0.05 where an exact PH-symmetric Hubbard doublet at nu=0 has arbitrary sign tie-break
    non_cnp = np.abs(nu_g) > 0.05
    if not np.any(non_cnp):
        non_cnp = np.ones_like(nu_g, dtype=bool)
    diff = r_pos[non_cnp] - r_mirror[non_cnp]
    ridge_rms = float(np.sqrt(np.mean(diff * diff)))
    ridge_offset = float(np.mean(0.5 * (r_pos[non_cnp] + r_pos[::-1][non_cnp])))

    return {
        "has_symmetric_overlap": True,
        "nu_sym_max": round(float(nu_sym), 4),
        "e_sym_max_meV": round(float(e_sym), 4),
        "map_pearson_r": round(pearson_r, 5),
        "map_l2_asymmetry": round(l2_asym, 5),
        "ridge_rms_diff_meV": round(ridge_rms, 4),
        "ridge_mean_offset_meV": round(ridge_offset, 4),
        "units": {"ridge_rms_diff_meV": "meV", "ridge_mean_offset_meV": "meV"},
    }


def extract_compressibility_features(
    nu: np.ndarray,
    dmu_dn: np.ndarray,
    *,
    nu_limit: float = 4.0,
    smooth_nu: float = 0.05,
    unit: str = "meV_per_nu",
) -> dict[str, Any]:
    """Extract cascade reset signatures from inverse compressibility dmu/dn(nu) or dmu/dnu(nu)."""
    nu_arr = np.asarray(nu, dtype=float)
    val_arr = np.asarray(dmu_dn, dtype=float)
    valid = np.isfinite(nu_arr) & np.isfinite(val_arr)
    nu_arr = nu_arr[valid]
    val_arr = val_arr[valid]

    order = np.argsort(nu_arr, kind="mergesort")
    nu_arr = nu_arr[order]
    val_arr = val_arr[order]

    sel = np.abs(nu_arr) <= float(nu_limit)
    if np.sum(sel) < 5:
        sel = np.ones(len(nu_arr), dtype=bool)
    nu_s = nu_arr[sel]
    val_s = val_arr[sel]

    # Resample onto a uniform nu grid for clean smoothing and peak detection
    dnu_raw = float(np.median(np.diff(nu_s))) if len(nu_s) > 1 else 0.05
    dnu_grid = min(max(dnu_raw, 0.01), 0.05)
    nu_u = np.arange(float(nu_s[0]), float(nu_s[-1]) + 0.5 * dnu_grid, dnu_grid)
    val_u = np.interp(nu_u, nu_s, val_s)
    if smooth_nu > 0 and len(nu_u) >= 5:
        val_sm = gaussian_filter1d(val_u, sigma=max(smooth_nu / dnu_grid, 0.5), mode="nearest")
    else:
        val_sm = val_u

    neg_frac = float(np.mean(val_sm < 0.0))
    span = float(np.percentile(val_sm, 95) - np.percentile(val_sm, 5))
    prom_thresh = max(0.08 * span, 1e-18)
    min_dist = max(int(round(0.45 / dnu_grid)), 1)
    pks, props = find_peaks(val_sm, prominence=prom_thresh, distance=min_dist)

    peaks_list: list[dict[str, Any]] = []
    for pos, idx in enumerate(pks):
        n_pk = float(nu_u[idx])
        k_near = int(np.round(n_pk))
        peaks_list.append(
            {
                "nu_peak": round(n_pk, 4),
                "height": float(val_sm[idx]),
                "prominence": float(props["prominences"][pos]),
                "nearest_k": k_near,
                "delta_nu": round(n_pk - k_near, 4),
            }
        )

    # Sector valleys (minimum inverse compressibility / strongest negative compressibility)
    valleys: dict[str, dict[str, Any]] = {}
    for k in range(-4, 4):
        smask = (nu_u >= k + 0.1) & (nu_u <= k + 0.9)
        if np.sum(smask) < 3:
            continue
        nu_sec = nu_u[smask]
        v_sec = val_sm[smask]
        imin = int(np.argmin(v_sec))
        valleys[f"({k},{k + 1})"] = {
            "nu_valley": round(float(nu_sec[imin]), 4),
            "min_value": float(v_sec[imin]),
            "is_negative": bool(v_sec[imin] < 0.0),
        }

    # Nearest peak value around each integer k
    integer_peaks: dict[str, dict[str, Any]] = {}
    for k in (-3, -2, -1, 0, 1, 2, 3):
        smask = (nu_u >= k - 0.35) & (nu_u <= k + 0.35)
        if np.sum(smask) < 3:
            continue
        nu_k = nu_u[smask]
        v_k = val_sm[smask]
        imax = int(np.argmax(v_k))
        integer_peaks[str(k)] = {
            "nu_max": round(float(nu_k[imax]), 4),
            "delta_nu": round(float(nu_k[imax]) - k, 4),
            "max_value": float(v_k[imax]),
        }

    return {
        "nu_range": [round(float(nu_s[0]), 4), round(float(nu_s[-1]), 4)],
        "negative_fraction": round(neg_frac, 4),
        "min_value": float(np.min(val_sm)),
        "median_value": float(np.median(val_sm)),
        "max_value": float(np.max(val_sm)),
        "n_peaks": len(peaks_list),
        "peaks": peaks_list,
        "integer_peaks": integer_peaks,
        "sector_valleys": valleys,
        "units": {"nu": "electrons_per_moire_cell", "dmu_dn": unit},
    }


def extract_mu_features(
    nu: np.ndarray,
    mu_meV: np.ndarray,
    *,
    nu_limit: float = 4.0,
    hartree_slope_meV_per_nu: float | None = None,
    smooth_nu: float = 0.08,
) -> dict[str, Any]:
    """Extract chemical-potential sawtooth & inverse-compressibility features from mu(nu).

    Supports direct comparison between IPT ``meta['mu']`` (which includes the uniform
    Hartree term ``V * nu``) and experimental ``mu_meV(nu)`` (``xiao2026``, ``zhang2026``).
    """
    nu_arr = np.asarray(nu, dtype=float)
    mu_arr = np.asarray(mu_meV, dtype=float)
    valid = np.isfinite(nu_arr) & np.isfinite(mu_arr)
    nu_arr = nu_arr[valid]
    mu_arr = mu_arr[valid]

    order = np.argsort(nu_arr, kind="mergesort")
    nu_arr = nu_arr[order]
    mu_arr = mu_arr[order]

    sel = np.abs(nu_arr) <= float(nu_limit)
    if np.sum(sel) < 5:
        sel = np.ones(len(nu_arr), dtype=bool)
    nu_s = nu_arr[sel]
    mu_s = mu_arr[sel]

    slope, intercept = np.polyfit(nu_s, mu_s, 1)
    mu_detrended = mu_s - (slope * nu_s + intercept)
    sawtooth_rms = float(np.sqrt(np.mean(mu_detrended * mu_detrended)))
    sawtooth_ptp = float(np.max(mu_detrended) - np.min(mu_detrended))

    # Derivative dmu/dnu in meV/nu (and Hartree-subtracted dmu_corr/dnu if provided)
    dnu_raw = float(np.median(np.diff(nu_s))) if len(nu_s) > 1 else 0.05
    dnu_grid = min(max(dnu_raw, 0.02), 0.05)
    nu_u = np.arange(float(nu_s[0]), float(nu_s[-1]) + 0.5 * dnu_grid, dnu_grid)
    mu_u = np.interp(nu_u, nu_s, mu_s)
    if smooth_nu > 0 and len(nu_u) >= 5:
        mu_sm = gaussian_filter1d(mu_u, sigma=max(smooth_nu / dnu_grid, 0.5), mode="nearest")
    else:
        mu_sm = mu_u
    dmu_dnu = np.gradient(mu_sm, nu_u)

    comp = extract_compressibility_features(
        nu_u, dmu_dnu, nu_limit=nu_limit, smooth_nu=0.0, unit="meV/nu"
    )

    # Sawtooth step heights Delta_mu(k) across integer fillings [k-0.25, k+0.25]
    integer_steps: dict[str, float] = {}
    for k in (-3, -2, -1, 0, 1, 2, 3):
        if k - 0.25 >= float(nu_s[0]) and k + 0.25 <= float(nu_s[-1]):
            mu_hi = float(np.interp(k + 0.25, nu_s, mu_s))
            mu_lo = float(np.interp(k - 0.25, nu_s, mu_s))
            integer_steps[str(k)] = round(mu_hi - mu_lo, 4)

    out: dict[str, Any] = {
        "nu_range": [round(float(nu_s[0]), 4), round(float(nu_s[-1]), 4)],
        "mu_min_meV": round(float(np.min(mu_s)), 4),
        "mu_max_meV": round(float(np.max(mu_s)), 4),
        "mu_span_meV": round(float(np.max(mu_s) - np.min(mu_s)), 4),
        "mean_slope_meV_per_nu": round(float(slope), 4),
        "sawtooth_rms_meV": round(sawtooth_rms, 4),
        "sawtooth_ptp_meV": round(sawtooth_ptp, 4),
        "integer_steps_0p5nu_meV": integer_steps,
        "dmu_dnu_features": comp,
        "units": {"mu": "meV", "nu": "electrons_per_moire_cell", "slope": "meV/nu"},
    }

    if hartree_slope_meV_per_nu is not None:
        mu_corr = mu_s - float(hartree_slope_meV_per_nu) * nu_s
        dmu_corr_dnu = dmu_dnu - float(hartree_slope_meV_per_nu)
        out["hartree_subtracted"] = {
            "hartree_slope_meV_per_nu": round(float(hartree_slope_meV_per_nu), 4),
            "mu_corr_span_meV": round(float(np.max(mu_corr) - np.min(mu_corr)), 4),
            "dmu_corr_dnu_features": extract_compressibility_features(
                nu_u, dmu_corr_dnu, nu_limit=nu_limit, smooth_nu=0.0, unit="meV/nu"
            ),
        }

    return out


def extract_all_features(
    M: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    *,
    label: str = "",
    tol_mev: float = 4.0,
    jump_mev: float = 7.0,
    emax: float = 60.0,
    emax_branch: float = 65.0,
    smooth_mev: float = 1.5,
) -> dict[str, Any]:
    """Unified JSON-serializable cascade feature summary with explicit physical units."""
    M_arr, E_arr, nu_arr = _ensure_ascending(M, E, nu)
    assert nu_arr is not None

    ridge_res = extract_ridge(M_arr, E_arr, emax=emax, smooth_mev=smooth_mev)
    pinned_res = extract_pinned_windows(
        M_arr, E_arr, nu_arr, tol_mev=tol_mev, emax=emax, smooth_mev=smooth_mev
    )
    resets_res = extract_resets(
        M_arr, E_arr, nu_arr, jump_mev=jump_mev, emax=emax, smooth_mev=smooth_mev, pin_tol_mev=tol_mev
    )
    branch_res = extract_branch_energies(
        M_arr, E_arr, nu_arr, emax=emax_branch, smooth_mev=smooth_mev
    )
    ph_res = particle_hole_asymmetry(
        M_arr, E_arr, nu_arr, emax=emax, smooth_mev=smooth_mev
    )

    E_ridge = ridge_res["E_ridge"]
    sec_valid = np.isfinite(ridge_res["E_secondary"])

    return {
        "label": str(label),
        "grid": {
            "n_E": int(len(E_arr)),
            "n_nu": int(len(nu_arr)),
            "E_range_meV": [round(float(E_arr[0]), 4), round(float(E_arr[-1]), 4)],
            "nu_range": [round(float(nu_arr[0]), 4), round(float(nu_arr[-1]), 4)],
        },
        "ridge_summary": {
            "median_abs_E_meV": round(float(np.median(np.abs(E_ridge))), 4),
            "p90_abs_E_meV": round(float(np.percentile(np.abs(E_ridge), 90)), 4),
            "max_abs_E_meV": round(float(np.max(np.abs(E_ridge))), 4),
            "mean_prominence": round(float(np.mean(ridge_res["prominence"])), 4),
            "mean_contrast": round(float(np.mean(ridge_res["contrast"])), 4),
            "secondary_peak_fraction": round(float(np.mean(sec_valid)), 4),
            "median_secondary_sep_meV": (
                round(float(np.median(np.abs(ridge_res["E_secondary"][sec_valid] - E_ridge[sec_valid]))), 4)
                if np.any(sec_valid)
                else None
            ),
        },
        "pinned": {
            "tol_mev": pinned_res["tol_mev"],
            "n_windows": pinned_res["n_windows"],
            "pinned_fraction": round(pinned_res["pinned_fraction"], 5),
            "pinned_fraction_cols": round(pinned_res["pinned_fraction_cols"], 5),
            "mean_window_width_nu": round(pinned_res["mean_window_width"], 5),
            "mean_window_width_interp_nu": round(pinned_res["mean_window_width_interp"], 5),
            "mean_inner_window_width_nu": round(pinned_res["mean_inner_window_width"], 5),
            "mean_inner_window_width_interp_nu": round(pinned_res["mean_inner_window_width_interp"], 5),
            "windows": pinned_res["windows"],
            "by_sector": pinned_res["by_sector"],
        },
        "resets": {
            "jump_mev_threshold": resets_res["jump_mev_threshold"],
            "n_resets": resets_res["n_resets"],
            "mean_outward_depin_offset_nu": (
                round(resets_res["mean_outward_depin_offset_nu"], 5)
                if resets_res["mean_outward_depin_offset_nu"] is not None
                else None
            ),
            "mean_outward_repin_offset_nu": (
                round(resets_res["mean_outward_repin_offset_nu"], 5)
                if resets_res["mean_outward_repin_offset_nu"] is not None
                else None
            ),
            "mean_unpinned_zone_width_nu": (
                round(resets_res["mean_unpinned_zone_width_nu"], 5)
                if resets_res["mean_unpinned_zone_width_nu"] is not None
                else None
            ),
            "by_integer": resets_res["by_integer"],
            "events": resets_res["resets"],
        },
        "branches": {
            "mean_branch_max_meV": branch_res["mean_branch_max_meV"],
            "mean_inner_branch_max_meV": branch_res["mean_inner_branch_max_meV"],
            "mean_Delta_H_meV": branch_res["mean_Delta_H_meV"],
            "sectors": branch_res["sectors"],
            "hubbard_splitting": branch_res["hubbard_splitting"],
        },
        "particle_hole": ph_res,
        "units": {
            "energy": "meV",
            "filling": "nu",
            "slope": "meV/nu",
        },
    }
