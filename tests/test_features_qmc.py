"""Unit and physics sanity tests for CT-QMC loaders and cascade feature extraction."""

from __future__ import annotations

import json
import numpy as np
import pytest
from cascade_hunters import io as ch_io

from mic3.features import (
    extract_all_features,
    extract_branch_energies,
    extract_compressibility_features,
    extract_mu_features,
    extract_pinned_windows,
    extract_resets,
    extract_ridge,
    particle_hole_asymmetry,
    preprocess_map,
)
from mic3.qmc import (
    list_qmc_cascades,
    list_qmc_temperatures,
    load_qmc_cascade,
    load_qmc_temperature,
)


def _make_synthetic_cascade(
    *,
    E: np.ndarray,
    nu: np.ndarray,
    pin_halfwidth: float = 0.25,
    branch_energy_mev: float = 20.0,
    hubbard_half_split_mev: float = 15.0,
    peak_sigma_mev: float = 2.5,
    energy_shift_mev: float = 0.0,
    add_remote_edge_bg: bool = False,
) -> np.ndarray:
    """Analytic synthetic cascade map M(E, nu) with exact known ground-truth features.

    For each sector (k, k+1) centered at c = k + 0.5:
    - Pinned for |nu - c| <= pin_halfwidth at E = 0 + energy_shift_mev (with gentle -2 meV/nu slope).
    - Near integer fillings |nu - k| <= 0.10: symmetric Hubbard doublet at +-hubbard_half_split_mev.
    - Between pinned edge and integer reset: branch at +-branch_energy_mev (sign -1 for nu > 0, +1 for nu < 0).
    """
    M = np.zeros((len(E), len(nu)), dtype=float)
    for j, n in enumerate(nu):
        k_near = int(np.round(n))
        k_sec = int(np.floor(n))
        center = k_sec + 0.5
        if abs(n - k_near) <= 0.09:
            # Split Hubbard doublet at integer filling
            e_lo = -hubbard_half_split_mev + energy_shift_mev
            e_hi = +hubbard_half_split_mev + energy_shift_mev
            # Slight deterministic asymmetry away from exact nu=0 matching PH symmetry
            w_lo = 1.0 + (0.15 if n > 0 else (-0.15 if n < 0 else 0.0))
            w_hi = 1.0 - (0.15 if n > 0 else (-0.15 if n < 0 else 0.0))
            col = (
                w_lo * np.exp(-0.5 * ((E - e_lo) / peak_sigma_mev) ** 2)
                + w_hi * np.exp(-0.5 * ((E - e_hi) / peak_sigma_mev) ** 2)
            )
        elif abs(n - center) <= pin_halfwidth:
            e0 = -2.0 * (n - center) + energy_shift_mev
            col = np.exp(-0.5 * ((E - e0) / peak_sigma_mev) ** 2)
        else:
            # Unpinned dispersing branch with exact particle-hole symmetry
            sgn = -1.0 if n >= 0 else 1.0
            e0 = sgn * branch_energy_mev + energy_shift_mev
            col = np.exp(-0.5 * ((E - e0) / peak_sigma_mev) ** 2)

        if add_remote_edge_bg:
            # Strong monotonically rising remote-band background toward |E| = 60 meV
            col = col + 1.35 * np.exp(-0.5 * ((np.abs(E) - 72.0) / 8.0) ** 2)
        M[:, j] = col
    return M


# ------------------------------------------------------------------ QMC loader tests
def test_all_qmc_cascades_load_cleanly():
    expected_T = {
        "cascade_plot_1": 5.8,
        "cascade_plot_2": 11.6,
        "cascade_plot_3": 11.6,
        "cascade_plot_4_G": 11.6,
        "cascade_plot_4_K": 11.6,
        "cascade_plot_5": 5.8,
        "cascade_plot_6": 46.4,
    }
    loaded = []
    for name in list_qmc_cascades():
        pts = ("G", "K") if name == "cascade_plot_4" else ("G",)
        for pt in pts:
            c = load_qmc_cascade(name, point=pt)
            loaded.append(c.name)
            assert c.A.ndim == 2
            assert c.A.shape == (len(c.w), len(c.nu))
            assert np.all(np.diff(c.w) > 0), f"{c.name}: w not strictly ascending"
            assert np.all(np.diff(c.nu) > 0), f"{c.name}: nu not strictly ascending"
            assert np.all(np.isfinite(c.A)), f"{c.name}: non-finite values in A"
            assert float(np.min(c.A)) >= 0.0, f"{c.name}: negative spectral weight"
            assert float(np.max(c.A)) > 0.0, f"{c.name}: zero spectral weight"
            assert c.meta["T_K"] == pytest.approx(expected_T[c.name])
            assert c.meta["units"]["w"] == "meV"

    assert set(loaded) == set(expected_T.keys())


def test_qmc_plot5_mirrored_particle_hole_symmetry():
    c = load_qmc_cascade("cascade_plot_5", mirror=True)
    assert c.nu[0] == pytest.approx(-2.55, abs=1e-6)
    assert c.nu[-1] == pytest.approx(2.55, abs=1e-6)
    assert np.allclose(c.nu, -c.nu[::-1], atol=1e-9)
    assert np.allclose(c.w, -c.w[::-1], atol=1e-9)
    # Away from nu=0 (where raw data has slight MC asymmetry), mirrored halves must match exactly
    neg = c.nu < -1e-9
    pos = c.nu > 1e-9
    assert np.allclose(c.A[:, pos], c.A[::-1, neg][:, ::-1], rtol=1e-12, atol=1e-12)


def test_qmc_temperature_loaders():
    expected_nu = {"temperature_plot_1": -2.0, "temperature_plot_2": -1.5, "temperature_plot_3": 0.0}
    for name in list_qmc_temperatures():
        t = load_qmc_temperature(name)
        assert t.A.shape == (len(t.w), len(t.T_K))
        assert t.nu == pytest.approx(expected_nu[name])
        assert np.all(np.diff(t.w) > 0)
        assert np.all(np.diff(t.T_K) > 0)
        assert np.all(np.isfinite(t.A))
        assert float(np.min(t.A)) >= 0.0
        assert t.T_K[-1] > 400.0


# ------------------------------------------------------------------ Synthetic recovery tests
def test_synthetic_cascade_known_answer_recovery():
    E = np.linspace(-80.0, 80.0, 641)  # 0.25 meV spacing
    nu = np.linspace(-3.0, 3.0, 241)  # 0.025 nu spacing
    M = _make_synthetic_cascade(
        E=E,
        nu=nu,
        pin_halfwidth=0.25,
        branch_energy_mev=20.0,
        hubbard_half_split_mev=15.0,
        peak_sigma_mev=2.5,
    )

    feats = extract_all_features(M, E, nu, label="synthetic_clean", tol_mev=4.0, jump_mev=7.0)
    # JSON-serializable check
    json.dumps(feats)

    # 6 pinned windows for sectors (-3,-2)..(2,3), each width ~0.50 nu
    assert feats["pinned"]["n_windows"] == 6
    assert feats["pinned"]["mean_inner_window_width_nu"] == pytest.approx(0.50, abs=0.05)
    assert feats["pinned"]["mean_inner_window_width_interp_nu"] == pytest.approx(0.50, abs=0.05)

    # Branch energy excursion should recover 20.0 meV within 0.5 meV
    assert feats["branches"]["mean_inner_branch_max_meV"] == pytest.approx(20.0, abs=0.5)

    # Integer Hubbard splitting Delta_H(k) should recover 2 * 15.0 = 30.0 meV within 0.5 meV
    for k in ("-2", "-1", "0", "1", "2"):
        assert feats["branches"]["hubbard_splitting"][k]["Delta_H_meV"] == pytest.approx(30.0, abs=0.5)

    # Exact PH symmetry
    assert feats["particle_hole"]["map_pearson_r"] > 0.995
    assert feats["particle_hole"]["ridge_rms_diff_meV"] < 0.5

    # Resets detected near integers
    assert feats["resets"]["n_resets"] >= 6


def test_synthetic_remote_background_and_nonuniform_energy_grid():
    # Quadratic non-uniform energy grid (similar to QMC cascade_plot_5)
    u = np.linspace(-1.0, 1.0, 201)
    E_nonunif = 80.0 * np.sign(u) * (np.abs(u) ** 1.5)
    nu = np.linspace(-2.0, 2.0, 161)

    M = _make_synthetic_cascade(
        E=E_nonunif,
        nu=nu,
        pin_halfwidth=0.25,
        branch_energy_mev=18.0,
        hubbard_half_split_mev=14.0,
        peak_sigma_mev=2.5,
        add_remote_edge_bg=True,
    )

    ridge = extract_ridge(M, E_nonunif, emax=60.0, smooth_mev=1.5)
    # At nu = 0.5 (center of pinned window), interior-peak finder must recover E ~ 0, not +-60 edge!
    j_half = int(np.argmin(np.abs(nu - 0.5)))
    assert abs(float(ridge["E_ridge"][j_half])) < 0.6

    # Verify asymmetry detection when shifting all energies by +8 meV
    M_asym = _make_synthetic_cascade(
        E=E_nonunif,
        nu=nu,
        pin_halfwidth=0.25,
        branch_energy_mev=18.0,
        hubbard_half_split_mev=14.0,
        energy_shift_mev=8.0,
    )
    ph_asym = particle_hole_asymmetry(M_asym, E_nonunif, nu, emax=60.0)
    assert ph_asym["ridge_mean_offset_meV"] == pytest.approx(8.0, abs=1.0)
    assert ph_asym["ridge_rms_diff_meV"] > 10.0


def test_synthetic_mu_and_compressibility_recovery():
    nu = np.linspace(-3.5, 3.5, 701)
    # Known sawtooth chemical potential: linear slope 8 meV/nu + periodic cascade steps at integers
    sawtooth = -3.0 * (nu - np.round(nu))
    # Smooth slightly near integer jumps
    mu_meV = 8.0 * nu + 4.0 * np.tanh(8.0 * (nu - np.round(nu))) - 4.0 * (nu - np.round(nu))
    # Ensure exact negative compressibility inside sectors
    mu_meV = 5.0 * nu - 3.5 * np.sin(2.0 * np.pi * nu) / (2.0 * np.pi) * 2.0 + 2.5 * np.tanh(
        6.0 * (nu - np.round(nu))
    )
    mu_f = extract_mu_features(nu, mu_meV)
    assert mu_f["mu_span_meV"] > 20.0
    assert mu_f["sawtooth_rms_meV"] > 0.5
    assert mu_f["dmu_dnu_features"]["n_peaks"] >= 5

    # Direct compressibility test with known negative regions
    dmu_dn = 10.0 * np.cos(2.0 * np.pi * nu)  # >0 near integers, <0 near half-integers (50% negative)
    comp = extract_compressibility_features(nu, dmu_dn, smooth_nu=0.02)
    assert comp["negative_fraction"] == pytest.approx(0.50, abs=0.05)
    assert comp["n_peaks"] >= 6


# ------------------------------------------------------------------ Physics bias test: IPT vs CT-QMC
def test_ipt_vs_qmc_bias_direction():
    """Verify IPT systematically produces narrower pinned windows, earlier depinning,
    wider unpinned Mott zones, and larger branch/Hubbard energies than CT-QMC cascade_plot_2."""
    qmc2 = load_qmc_cascade("cascade_plot_2")
    f_qmc = extract_all_features(qmc2.A, qmc2.w, qmc2.nu, label="qmc_plot_2")

    for ipt_name in ("th1.04_xi10_eps6", "th1.06_xi10_eps6"):
        th = ch_io.load_theory(ipt_name, mirror=True)
        f_ipt = extract_all_features((th.Af + th.Ac).T, th.w, th.nu, label=ipt_name)

        # 1. IPT pinned windows are strictly narrower than QMC
        assert f_ipt["pinned"]["pinned_fraction"] < f_qmc["pinned"]["pinned_fraction"] - 0.15
        assert (
            f_ipt["pinned"]["mean_inner_window_width_interp_nu"]
            < f_qmc["pinned"]["mean_inner_window_width_interp_nu"] - 0.20
        )

        # 2. IPT leaves the pinned window (depins) earlier before integer |k| than QMC
        assert (
            f_ipt["resets"]["mean_outward_depin_offset_nu"]
            < f_qmc["resets"]["mean_outward_depin_offset_nu"] - 0.05
        )

        # 3. IPT has a wider unpinned Mott zone around integer fillings
        assert (
            f_ipt["resets"]["mean_unpinned_zone_width_nu"]
            > f_qmc["resets"]["mean_unpinned_zone_width_nu"] + 0.15
        )

        # 4. IPT overestimates branch excursion and CNP Hubbard splitting vs QMC
        assert f_ipt["branches"]["mean_inner_branch_max_meV"] > 1.5 * f_qmc["branches"]["mean_inner_branch_max_meV"]
        dh_ipt_0 = f_ipt["branches"]["hubbard_splitting"]["0"]["Delta_H_meV"]
        dh_qmc_0 = f_qmc["branches"]["hubbard_splitting"]["0"]["Delta_H_meV"]
        assert dh_ipt_0 > 1.5 * dh_qmc_0
