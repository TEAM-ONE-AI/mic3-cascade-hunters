"""Numba-accelerated forward STM cascade operator and profile log-likelihood.

Faithfully implements the forward measurement physics of ``cascade_hunters._pseudoexp``:
1. LDOS linear combination: L = A_f + r_cf * A_c
2. Filling smearing: 7-point Gauss-Hermite quadrature in nu
3. Energy resolution broadening along omega (pre-broadened multi-scale bank for
   fast optimization, plus exact thermal * lock-in * Gaussian convolution for refinement)
4. Bias offset + tip-induced gating shear: E_eff = V - dE0 - gamma_tip * nu
5. Smooth transmission/tip-DOS background tau(V) = exp(b1 * V/100 + b2 * (V/100)^2)
   and STM constant-current setpoint normalization I(V_set) = I_set
6. Heteroscedastic Huberized negative log-likelihood matching Stage 6 noise statistics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

import cascade_hunters as ch
from cascade_hunters._pseudoexp import KB, TheoryCascade, broaden

# Fixed 7-point probabilist Gauss-Hermite quadrature nodes/weights (matching _pseudoexp.py)
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(7)
_GH_X = np.ascontiguousarray(_GH_X, dtype=np.float64)
_GH_W = np.ascontiguousarray(_GH_W / _GH_W.sum(), dtype=np.float64)

# Multi-scale Gaussian sigma_E bank in meV for Stage 2 fast continuous optimization
DEFAULT_SIGMA_GRID = np.array(
    [0.0, 0.35, 0.70, 1.10, 1.55, 2.05, 2.65, 3.40, 4.40, 5.80, 7.60],
    dtype=np.float64,
)

# Energy window kept for fast tables (meV): +/-120 meV gives >40 meV padding around +/-75 mV
W_CLIP_MEV = 120.0
COARSE_SIGMA_E = 2.6  # meV


@njit(cache=True)
def gate_to_nu_nb(
    gate: np.ndarray,
    v_cnp: float,
    dv_per_nu: float,
    c_nl: float,
) -> np.ndarray:
    """Inverse of V_g = V_cnp + nu * dV_per_nu + c_nl * nu^2."""
    n = gate.shape[0]
    out = np.empty(n, dtype=np.float64)
    if abs(c_nl) < 1e-12:
        inv_dv = 1.0 / dv_per_nu
        for j in range(n):
            out[j] = (gate[j] - v_cnp) * inv_dv
        return out
    for j in range(n):
        c = v_cnp - gate[j]
        disc = dv_per_nu * dv_per_nu - 4.0 * c_nl * c
        if disc < 1e-6:
            disc = 1e-6
        out[j] = (-dv_per_nu + math.sqrt(disc)) / (2.0 * c_nl)
    return out


@njit(cache=True)
def _nearest_nu_idx(tnu: np.ndarray, q: float) -> int:
    """Binary search for nearest filling grid index in sorted tnu."""
    n = tnu.shape[0]
    if q <= tnu[0]:
        return 0
    if q >= tnu[n - 1]:
        return n - 1
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if tnu[mid] <= q:
            lo = mid
        else:
            hi = mid
    if abs(tnu[hi] - q) < abs(q - tnu[lo]):
        return hi
    return lo


@njit(cache=True)
def _interp_nu_idx_wt(tnu: np.ndarray, q: float) -> tuple[int, int, float]:
    """Binary search for linear interpolation bracketing indices (i0, i1, frac)."""
    n = tnu.shape[0]
    if q <= tnu[0]:
        return 0, 0, 0.0
    if q >= tnu[n - 1]:
        return n - 1, n - 1, 0.0
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if tnu[mid] <= q:
            lo = mid
        else:
            hi = mid
    denom = tnu[hi] - tnu[lo]
    if denom <= 1e-12:
        return lo, lo, 0.0
    return lo, hi, (q - tnu[lo]) / denom


@njit(cache=True)
def render_from_table_nb(
    Af: np.ndarray,
    Ac: np.ndarray,
    tnu: np.ndarray,
    w0: float,
    dw: float,
    bias: np.ndarray,
    gate: np.ndarray,
    v_cnp: float,
    dv_per_nu: float,
    c_nl: float,
    de0: float,
    gamma_tip: float,
    sigma_nu: float,
    r_cf: float,
    gh_x: np.ndarray,
    gh_w: np.ndarray,
    smooth_nu: bool,
) -> np.ndarray:
    """Render L_tip(bias, gate) from a single pre-broadened (Af, Ac) table.

    Parameters
    ----------
    Af, Ac : (n_nu, n_w) float64/float32 arrays on uniform energy grid w0 + k * dw.
    smooth_nu : If True, linearly interpolates along nu (smooth objective for opt).
                If False, snaps each quadrature point to nearest tnu (exact _pseudoexp).
    """
    n_bias = bias.shape[0]
    n_gate = gate.shape[0]
    n_w = Af.shape[1]
    inv_dw = 1.0 / dw
    nu_true = gate_to_nu_nb(gate, v_cnp, dv_per_nu, c_nl)
    out = np.empty((n_bias, n_gate), dtype=np.float64)

    use_gh = sigma_nu > 1e-5
    n_gh = gh_x.shape[0] if use_gh else 1
    row_buf = np.empty(n_w, dtype=np.float64)
    # Only compute the energy index slice needed for this column
    for j in range(n_gate):
        nj = nu_true[j]
        shift = de0 + gamma_tip * nj
        # Determine required w index bounds for this column
        e_min = bias[0] - shift
        e_max = bias[n_bias - 1] - shift
        if e_min > e_max:
            e_min, e_max = e_max, e_min
        k_lo = int(math.floor((e_min - w0) * inv_dw)) - 1
        k_hi = int(math.ceil((e_max - w0) * inv_dw)) + 2
        if k_lo < 0:
            k_lo = 0
        if k_hi > n_w:
            k_hi = n_w

        for k in range(k_lo, k_hi):
            row_buf[k] = 0.0

        if smooth_nu:
            for m in range(n_gh):
                q = nj + sigma_nu * gh_x[m] if use_gh else nj
                wt = gh_w[m] if use_gh else 1.0
                i0, i1, frac = _interp_nu_idx_wt(tnu, q)
                w0_nu = wt * (1.0 - frac)
                w1_nu = wt * frac
                if i0 == i1:
                    for k in range(k_lo, k_hi):
                        row_buf[k] += wt * (Af[i0, k] + r_cf * Ac[i0, k])
                else:
                    for k in range(k_lo, k_hi):
                        v0 = Af[i0, k] + r_cf * Ac[i0, k]
                        v1 = Af[i1, k] + r_cf * Ac[i1, k]
                        row_buf[k] += w0_nu * v0 + w1_nu * v1
        else:
            for m in range(n_gh):
                q = nj + sigma_nu * gh_x[m] if use_gh else nj
                wt = gh_w[m] if use_gh else 1.0
                idx = _nearest_nu_idx(tnu, q)
                for k in range(k_lo, k_hi):
                    row_buf[k] += wt * (Af[idx, k] + r_cf * Ac[idx, k])

        # Interpolate onto bias - de0 - gamma_tip * nj
        for i in range(n_bias):
            pos = (bias[i] - shift - w0) * inv_dw
            if pos <= 0.0:
                out[i, j] = row_buf[0]
            elif pos >= n_w - 1:
                out[i, j] = row_buf[n_w - 1]
            else:
                k0 = int(pos)
                f = pos - k0
                out[i, j] = row_buf[k0] * (1.0 - f) + row_buf[k0 + 1] * f
    return out


@njit(cache=True)
def render_multiscale_nb(
    Af_bank: np.ndarray,
    Ac_bank: np.ndarray,
    sig_grid: np.ndarray,
    tnu: np.ndarray,
    w0: float,
    dw: float,
    bias: np.ndarray,
    gate: np.ndarray,
    v_cnp: float,
    dv_per_nu: float,
    c_nl: float,
    de0: float,
    gamma_tip: float,
    sigma_e: float,
    sigma_nu: float,
    r_cf: float,
    gh_x: np.ndarray,
    gh_w: np.ndarray,
    smooth_nu: bool,
) -> np.ndarray:
    """Render L_tip(bias, gate) interpolating across the pre-broadened sigma_E bank."""
    n_sig = sig_grid.shape[0]
    if sigma_e <= sig_grid[0]:
        return render_from_table_nb(
            Af_bank[0], Ac_bank[0], tnu, w0, dw, bias, gate,
            v_cnp, dv_per_nu, c_nl, de0, gamma_tip, sigma_nu, r_cf,
            gh_x, gh_w, smooth_nu,
        )
    if sigma_e >= sig_grid[n_sig - 1]:
        return render_from_table_nb(
            Af_bank[n_sig - 1], Ac_bank[n_sig - 1], tnu, w0, dw, bias, gate,
            v_cnp, dv_per_nu, c_nl, de0, gamma_tip, sigma_nu, r_cf,
            gh_x, gh_w, smooth_nu,
        )
    # Find bracketing sigma levels
    s0 = 0
    for idx in range(n_sig - 1):
        if sig_grid[idx] <= sigma_e <= sig_grid[idx + 1]:
            s0 = idx
            break
    s1 = s0 + 1
    fs = (sigma_e - sig_grid[s0]) / (sig_grid[s1] - sig_grid[s0])
    L0 = render_from_table_nb(
        Af_bank[s0], Ac_bank[s0], tnu, w0, dw, bias, gate,
        v_cnp, dv_per_nu, c_nl, de0, gamma_tip, sigma_nu, r_cf,
        gh_x, gh_w, smooth_nu,
    )
    if fs < 1e-6:
        return L0
    L1 = render_from_table_nb(
        Af_bank[s1], Ac_bank[s1], tnu, w0, dw, bias, gate,
        v_cnp, dv_per_nu, c_nl, de0, gamma_tip, sigma_nu, r_cf,
        gh_x, gh_w, smooth_nu,
    )
    n_bias, n_gate = L0.shape
    out = np.empty((n_bias, n_gate), dtype=np.float64)
    om = 1.0 - fs
    for i in range(n_bias):
        for j in range(n_gate):
            out[i, j] = om * L0[i, j] + fs * L1[i, j]
    return out


@njit(cache=True)
def _huber(r: float, delta: float) -> float:
    ar = abs(r)
    if ar <= delta:
        return 0.5 * r * r
    return delta * (ar - 0.5 * delta)


@njit(cache=True)
def _setpoint_scales_nb(
    g_raw: np.ndarray,
    bias: np.ndarray,
    v_set: float,
    i_set: float,
) -> np.ndarray:
    """Compute exact STM setpoint scaling s_j = 1e3 * I_set / I_raw(V_set, j).

    Matches `_pseudoexp.py` lines 203-209.
    """
    n_bias, n_gate = g_raw.shape
    scales = np.empty(n_gate, dtype=np.float64)
    # Locate V=0 and V=v_set interpolation indices once
    # Assumes bias is monotonically increasing
    i0 = 0
    for i in range(n_bias - 1):
        if bias[i] <= 0.0 <= bias[i + 1]:
            i0 = i
            break
    f0 = (0.0 - bias[i0]) / (bias[i0 + 1] - bias[i0]) if n_bias > 1 else 0.0

    # Handle v_set (typically bias[0] = -75 mV)
    if v_set <= bias[0]:
        iset_idx = 0
        fset = 0.0
    elif v_set >= bias[n_bias - 1]:
        iset_idx = n_bias - 2
        fset = 1.0
    else:
        iset_idx = 0
        for i in range(n_bias - 1):
            if bias[i] <= v_set <= bias[i + 1]:
                iset_idx = i
                break
        fset = (v_set - bias[iset_idx]) / (bias[iset_idx + 1] - bias[iset_idx])

    for j in range(n_gate):
        # Cumulative trapezoidal integral
        cum = 0.0
        val_zero = 0.0
        val_set = 0.0
        if iset_idx == 0 and fset == 0.0:
            val_set = 0.0
        for i in range(n_bias - 1):
            step = 0.5 * (g_raw[i, j] + g_raw[i + 1, j]) * (bias[i + 1] - bias[i])
            prev = cum
            cum += step
            if i == i0:
                val_zero = prev + f0 * step
            if i == iset_idx and not (iset_idx == 0 and fset == 0.0):
                val_set = prev + fset * step
        i_at_set = val_set - val_zero
        if abs(i_at_set) > 1e-12:
            scales[j] = 1e3 * i_set / i_at_set
        else:
            scales[j] = 0.0
    return scales


@njit(cache=True)
def profile_nll_nb(
    Y: np.ndarray,
    L_tip: np.ndarray,
    bias: np.ndarray,
    col_weights: np.ndarray,
    use_setpoint: bool,
    v_set: float,
    i_set: float,
    sigma_w: float,
    sigma_f: float,
    med_y: float,
    b1_prior_sd: float,
    b2_prior_sd: float,
    huber_delta: float,
    n_alt: int,
) -> tuple[float, float, float]:
    """Compute profiled Huberized heteroscedastic NLL over smooth background tau(V)
    and per-column scales a_j.

    tau(V) = exp(b1 * u + b2 * u^2), u = V / 100 mV.
    Returns (nll, b1, b2).
    """
    n_bias, n_gate = Y.shape
    u = np.empty(n_bias, dtype=np.float64)
    u2 = np.empty(n_bias, dtype=np.float64)
    for i in range(n_bias):
        ui = bias[i] * 0.01
        u[i] = ui
        u2[i] = ui * ui

    b1 = 0.0
    b2 = 0.0
    tau = np.ones(n_bias, dtype=np.float64)
    a_col = np.ones(n_gate, dtype=np.float64)
    g_raw = np.empty((n_bias, n_gate), dtype=np.float64)
    inv_b1_var = 1.0 / (b1_prior_sd * b1_prior_sd)
    inv_b2_var = 1.0 / (b2_prior_sd * b2_prior_sd)
    floor_var = (sigma_f * med_y) * (sigma_f * med_y)
    if floor_var < 1e-12:
        floor_var = 1e-12

    for it in range(n_alt):
        for i in range(n_bias):
            val = b1 * u[i] + b2 * u2[i]
            if val > 2.5:
                val = 2.5
            elif val < -2.5:
                val = -2.5
            tau[i] = math.exp(val)

        if use_setpoint:
            for i in range(n_bias):
                ti = tau[i]
                for j in range(n_gate):
                    g_raw[i, j] = ti * L_tip[i, j]
            a_col = _setpoint_scales_nb(g_raw, bias, v_set, i_set)
            # Allow tiny global multiplicative calibration factor if needed? No, I_set is exact.
        else:
            for j in range(n_gate):
                num = 0.0
                den = 0.0
                for i in range(n_bias):
                    m = tau[i] * L_tip[i, j]
                    yij = Y[i, j]
                    yp = yij if yij > 0.0 else 0.0
                    inv_v = 1.0 / (sigma_w * sigma_w * yp * yp + floor_var)
                    num += inv_v * yij * m
                    den += inv_v * m * m
                a_col[j] = num / den if den > 1e-12 else 0.0
                if a_col[j] < 0.0:
                    a_col[j] = 0.0

        # Gauss-Newton update on (b1, b2) holding a_col fixed
        h11 = inv_b1_var
        h12 = 0.0
        h22 = inv_b2_var
        g1 = -b1 * inv_b1_var
        g2 = -b2 * inv_b2_var

        for j in range(n_gate):
            wj = col_weights[j]
            if wj <= 0.0:
                continue
            aj = a_col[j]
            if aj <= 0.0:
                continue
            for i in range(n_bias):
                pred = aj * tau[i] * L_tip[i, j]
                res = Y[i, j] - pred
                var = (sigma_w * pred) * (sigma_w * pred) + floor_var
                # Huber IRLS weight
                inv_sd = 1.0 / math.sqrt(var)
                ar = abs(res) * inv_sd
                hw = 1.0 if ar <= huber_delta else (huber_delta / ar)
                w_eff = wj * hw / var
                # d(pred)/db1 = pred * u_i, d(pred)/db2 = pred * u_i^2
                j1 = pred * u[i]
                j2 = pred * u2[i]
                h11 += w_eff * j1 * j1
                h12 += w_eff * j1 * j2
                h22 += w_eff * j2 * j2
                g1 += w_eff * j1 * res
                g2 += w_eff * j2 * res

        det = h11 * h22 - h12 * h12
        if det > 1e-15:
            db1 = (h22 * g1 - h12 * g2) / det
            db2 = (-h12 * g1 + h11 * g2) / det
            # Damped step for stability
            if db1 > 0.4:
                db1 = 0.4
            elif db1 < -0.4:
                db1 = -0.4
            if db2 > 0.4:
                db2 = 0.4
            elif db2 < -0.4:
                db2 = -0.4
            b1 += db1
            b2 += db2
            if b1 > 1.2:
                b1 = 1.2
            elif b1 < -1.2:
                b1 = -1.2
            if b2 > 1.2:
                b2 = 1.2
            elif b2 < -1.2:
                b2 = -1.2

    # Final tau and scales
    for i in range(n_bias):
        tau[i] = math.exp(b1 * u[i] + b2 * u2[i])
    if use_setpoint:
        for i in range(n_bias):
            ti = tau[i]
            for j in range(n_gate):
                g_raw[i, j] = ti * L_tip[i, j]
        a_col = _setpoint_scales_nb(g_raw, bias, v_set, i_set)
    else:
        for j in range(n_gate):
            num = 0.0
            den = 0.0
            for i in range(n_bias):
                m = tau[i] * L_tip[i, j]
                yij = Y[i, j]
                yp = yij if yij > 0.0 else 0.0
                inv_v = 1.0 / (sigma_w * sigma_w * yp * yp + floor_var)
                num += inv_v * yij * m
                den += inv_v * m * m
            a_col[j] = num / den if den > 1e-12 else 0.0
            if a_col[j] < 0.0:
                a_col[j] = 0.0

    # Evaluate final Huberized heteroscedastic NLL + background prior
    nll = 0.5 * (b1 * b1 * inv_b1_var + b2 * b2 * inv_b2_var)
    for j in range(n_gate):
        wj = col_weights[j]
        if wj <= 0.0:
            continue
        aj = a_col[j]
        for i in range(n_bias):
            pred = aj * tau[i] * L_tip[i, j]
            var = (sigma_w * pred) * (sigma_w * pred) + floor_var
            r = (Y[i, j] - pred) / math.sqrt(var)
            # Include 0.5*log(var) gently? Using observed-variance stabilization avoids
            # variance-inflation bias while staying true to heteroscedastic WLS.
            nll += wj * _huber(r, huber_delta)
    return nll, b1, b2


@njit(cache=True)
def fast_corr_score_nb(
    Y_norm: np.ndarray,
    L_tip: np.ndarray,
    col_weights: np.ndarray,
) -> float:
    """Fast column-normalized weighted Pearson correlation for Stage 1 coarse screening."""
    n_bias, n_gate = Y_norm.shape
    # Normalize each column of L_tip to unit mean, then compute weighted Pearson corr
    sum_w = 0.0
    mean_y = 0.0
    mean_l = 0.0
    L_norm = np.empty((n_bias, n_gate), dtype=np.float64)
    for j in range(n_gate):
        col_sum = 0.0
        for i in range(n_bias):
            v = L_tip[i, j]
            if v < 0.0:
                v = 0.0
            L_norm[i, j] = v
            col_sum += v
        inv_m = n_bias / (col_sum + 1e-12)
        wj = col_weights[j]
        for i in range(n_bias):
            lv = L_norm[i, j] * inv_m
            L_norm[i, j] = lv
            mean_y += wj * Y_norm[i, j]
            mean_l += wj * lv
            sum_w += wj
    if sum_w <= 0.0:
        return -1.0
    mean_y /= sum_w
    mean_l /= sum_w
    cov = 0.0
    vy = 0.0
    vl = 0.0
    for j in range(n_gate):
        wj = col_weights[j]
        for i in range(n_bias):
            dy = Y_norm[i, j] - mean_y
            dl = L_norm[i, j] - mean_l
            cov += wj * dy * dl
            vy += wj * dy * dy
            vl += wj * dl * dl
    denom = math.sqrt(vy * vl) + 1e-12
    return cov / denom


@dataclass
class CascadeEntry:
    name: str
    theta: float
    eps: float
    w0w1: float
    xi_nm: float
    T_K: float
    tnu: np.ndarray
    w_sub: np.ndarray
    w0: float
    dw: float
    Af_raw: np.ndarray
    Ac_raw: np.ndarray
    Af_coarse: np.ndarray
    Ac_coarse: np.ndarray
    Af_bank: np.ndarray | None = None
    Ac_bank: np.ndarray | None = None


class CascadeBank:
    """In-memory bank of all IPT theory cascades (+ optional off-grid additions)."""

    def __init__(
        self,
        sigma_grid: np.ndarray = DEFAULT_SIGMA_GRID,
        w_clip: float = W_CLIP_MEV,
        extra_cascades: Sequence[tuple[dict, TheoryCascade]] | None = None,
    ) -> None:
        self.sigma_grid = np.ascontiguousarray(sigma_grid, dtype=np.float64)
        self.w_clip = float(w_clip)
        self.entries: list[CascadeEntry] = []
        self.by_name: dict[str, CascadeEntry] = {}

        for row in ch.theory_index():
            tc = ch.load_theory(row["name"], mirror=True)
            entry = self._build_entry(row, tc)
            self.entries.append(entry)
            self.by_name[entry.name] = entry

        if extra_cascades:
            for meta_row, tc in extra_cascades:
                entry = self._build_entry(meta_row, tc)
                self.entries.append(entry)
                self.by_name[entry.name] = entry

    def _build_entry(self, row: dict, tc: TheoryCascade) -> CascadeEntry:
        sel = np.abs(tc.w) <= self.w_clip + 1e-9
        w_sub = np.ascontiguousarray(tc.w[sel], dtype=np.float64)
        dw = float(w_sub[1] - w_sub[0])
        w0 = float(w_sub[0])
        tnu = np.ascontiguousarray(tc.nu, dtype=np.float64)
        Af_raw = np.ascontiguousarray(tc.Af[:, sel], dtype=np.float64)
        Ac_raw = np.ascontiguousarray(tc.Ac[:, sel], dtype=np.float64)
        sig_pix = COARSE_SIGMA_E / dw
        Af_coarse = np.ascontiguousarray(
            gaussian_filter1d(Af_raw, sig_pix, axis=1), dtype=np.float64
        )
        Ac_coarse = np.ascontiguousarray(
            gaussian_filter1d(Ac_raw, sig_pix, axis=1), dtype=np.float64
        )
        return CascadeEntry(
            name=str(row["name"]),
            theta=float(row["theta"]),
            eps=float(row["eps"]),
            w0w1=float(row["w0w1"]),
            xi_nm=float(row.get("xi_nm", 10.0)),
            T_K=float(row.get("T_K", tc.meta.get("T", 11.6))),
            tnu=tnu,
            w_sub=w_sub,
            w0=w0,
            dw=dw,
            Af_raw=Af_raw,
            Ac_raw=Ac_raw,
            Af_coarse=Af_coarse,
            Ac_coarse=Ac_coarse,
        )

    def ensure_multiscale(self, entry: CascadeEntry) -> tuple[np.ndarray, np.ndarray]:
        """Lazily build and cache the pre-broadened sigma_E bank for one cascade."""
        if entry.Af_bank is not None and entry.Ac_bank is not None:
            return entry.Af_bank, entry.Ac_bank
        n_sig = len(self.sigma_grid)
        n_nu, n_w = entry.Af_raw.shape
        Af_bank = np.empty((n_sig, n_nu, n_w), dtype=np.float64)
        Ac_bank = np.empty((n_sig, n_nu, n_w), dtype=np.float64)
        for k, s in enumerate(self.sigma_grid):
            if s <= 1e-6:
                Af_bank[k] = entry.Af_raw
                Ac_bank[k] = entry.Ac_raw
            else:
                sp = s / entry.dw
                Af_bank[k] = gaussian_filter1d(entry.Af_raw, sp, axis=1)
                Ac_bank[k] = gaussian_filter1d(entry.Ac_raw, sp, axis=1)
        entry.Af_bank = Af_bank
        entry.Ac_bank = Ac_bank
        return Af_bank, Ac_bank

    def render_exact_broadened(
        self,
        entry: CascadeEntry,
        bias: np.ndarray,
        gate: np.ndarray,
        v_cnp: float,
        dv_per_nu: float,
        c_nl: float,
        de0: float,
        gamma_tip: float,
        t_exp: float,
        v_mod: float,
        sigma_e: float,
        sigma_nu: float,
        r_cf: float,
        smooth_nu: bool = False,
    ) -> np.ndarray:
        """Exact forward broadening (thermal * lock-in * Gaussian) using exact kernel."""
        L_base = entry.Af_raw + r_cf * entry.Ac_raw
        L_b = broaden(L_base, entry.w_sub, t_exp, v_mod, sigma_e)
        zeros = np.zeros_like(L_b)
        return render_from_table_nb(
            np.ascontiguousarray(L_b, dtype=np.float64),
            zeros,
            entry.tnu,
            entry.w0,
            entry.dw,
            np.ascontiguousarray(bias, dtype=np.float64),
            np.ascontiguousarray(gate, dtype=np.float64),
            float(v_cnp),
            float(dv_per_nu),
            float(c_nl),
            float(de0),
            float(gamma_tip),
            float(sigma_nu),
            0.0,
            _GH_X,
            _GH_W,
            smooth_nu,
        )


def effective_sigma_e(t_exp: float, v_mod: float, sigma_e: float) -> float:
    """Equivalent Gaussian std (meV) matching variance of thermal * lock-in * Gaussian."""
    s_th = (math.pi / math.sqrt(3.0)) * KB * max(t_exp, 0.0)
    s_li = 0.5 * max(v_mod, 0.0)
    s_g = max(sigma_e, 0.0)
    return math.sqrt(s_th * s_th + s_li * s_li + s_g * s_g)


def preprocess_observation(
    didv: np.ndarray,
    bias: np.ndarray,
    gate: np.ndarray,
    current: np.ndarray | None = None,
    v_set: float = -75.0,
    i_set: float = -0.55,
) -> dict:
    """Prepare observation arrays for likelihood evaluation & glitch weighting.

    When `current` is supplied and matches the STM setpoint convention (I(V_set) ~ I_set),
    corrects per-column multiplicative jitter & tip glitches via `scale_j = I(V_set, j) / I_set`
    and assigns inverse-variance weights `w_j = min(1.0, scale_j^2)` to downweight severe
    downward-glitch columns where additive noise_floor dominates.
    """
    bias = np.ascontiguousarray(bias, dtype=np.float64)
    gate = np.ascontiguousarray(gate, dtype=np.float64)
    Y_raw = np.ascontiguousarray(didv, dtype=np.float64)
    n_bias, n_gate = Y_raw.shape

    use_setpoint = False
    Y_corr = Y_raw.copy()
    col_weights = np.ones(n_gate, dtype=np.float64)

    if current is not None and current.shape == Y_raw.shape and abs(i_set) > 1e-6:
        curr = np.asarray(current, dtype=np.float64)
        # Interpolate current at v_set along bias
        i_at_set = np.array([np.interp(v_set, bias, curr[:, j]) for j in range(n_gate)])
        ratios = i_at_set / i_set
        med_ratio = float(np.nanmedian(ratios))
        # Sanity check: setpoint convention holds if median ratio is near 1.0 and positive
        if np.isfinite(med_ratio) and 0.5 <= med_ratio <= 2.0 and np.median(ratios > 0) > 0.9:
            use_setpoint = True
            for j in range(n_gate):
                rj = ratios[j]
                if np.isfinite(rj) and rj > 0.15:
                    Y_corr[:, j] = Y_raw[:, j] / rj
                    # Downweight severely suppressed glitch columns & extreme upward glitches
                    col_weights[j] = min(1.0, rj * rj) if rj < 1.0 else min(1.0, 2.0 / rj)
                else:
                    col_weights[j] = 0.0

    # Also downweight any NaN/Inf columns
    for j in range(n_gate):
        if not np.all(np.isfinite(Y_corr[:, j])):
            col_weights[j] = 0.0
            Y_corr[:, j] = np.nan_to_num(Y_corr[:, j], nan=0.0, posinf=0.0, neginf=0.0)

    # Pre-compute column-normalized smoothed map for Stage 1 coarse alignment
    Y_clip = np.clip(Y_corr, 0.0, None)
    col_means = Y_clip.mean(axis=0, keepdims=True) + 1e-12
    Y_norm_raw = Y_clip / col_means
    dw_obs = abs(float(bias[1] - bias[0])) if n_bias > 1 else 0.8
    Y_norm_coarse = np.ascontiguousarray(
        gaussian_filter1d(Y_norm_raw, max(COARSE_SIGMA_E / dw_obs, 0.5), axis=0),
        dtype=np.float64,
    )
    med_y = float(np.nanmedian(Y_clip[Y_clip > 0])) if np.any(Y_clip > 0) else 1.0

    return dict(
        bias=bias,
        gate=gate,
        Y_corr=np.ascontiguousarray(Y_corr, dtype=np.float64),
        Y_raw=Y_raw,
        Y_norm_coarse=Y_norm_coarse,
        col_weights=np.ascontiguousarray(col_weights, dtype=np.float64),
        use_setpoint=use_setpoint,
        v_set=float(v_set),
        i_set=float(i_set),
        med_y=med_y,
    )
