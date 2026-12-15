"""Loaders for Lorenzo Crippa's CT-QMC reference spectra under $CASCADE_HUNTERS_DATA/theory/qmc/.

All cascade maps are returned with energy-first convention:
    A.shape == (len(w), len(nu))
matching ``cascade_hunters`` (bias/energy on axis 0, filling/gate on axis 1).
Both ``w`` (in meV) and ``nu`` (filling w.r.t. charge neutrality) are sorted
strictly ascending, with duplicate grid points merged cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from cascade_hunters import io as ch_io


@dataclass
class QMCCascade:
    """Standardized CT-QMC cascade spectral map A(w, nu)."""

    name: str
    w: np.ndarray  # (n_w,) meV, strictly ascending
    nu: np.ndarray  # (n_nu,) electrons per moire cell, strictly ascending
    A: np.ndarray  # (n_w, n_nu) spectral function (energy-first, >= 0)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class QMCTemperature:
    """Standardized CT-QMC temperature-dependent spectral map A(w, T) at fixed nu."""

    name: str
    w: np.ndarray  # (n_w,) meV, strictly ascending
    T_K: np.ndarray  # (n_T,) K, strictly ascending
    A: np.ndarray  # (n_w, n_T) spectral function (energy-first, >= 0)
    nu: float
    meta: dict[str, Any] = field(default_factory=dict)


_CASCADE_SPECS: dict[str, dict[str, Any]] = {
    "cascade_plot_1": {
        "model": "8-band (Madrid)",
        "T_K": 5.8,
        "strain_pct": 0.0,
        "order": "symmetric",
        "k_point": "local",
        "units": {"w": "meV", "nu": "electrons_per_moire_cell", "A": "arb_spectral_weight"},
    },
    "cascade_plot_2": {
        "file": "aw_tot.dat",
        "nu_offset": 12.0,
        "model": "THF",
        "T_K": 11.6,
        "strain_pct": 0.0,
        "order": "symmetric",
        "k_point": "local",
        "units": {"w": "meV", "nu": "electrons_per_moire_cell", "A": "meV^-1"},
    },
    "cascade_plot_3": {
        "file": "aw_tot.dat",
        "nu_offset": 12.0,
        "model": "THF",
        "T_K": 11.6,
        "strain_pct": 0.15,
        "order": "symmetric",
        "k_point": "local",
        "units": {"w": "meV", "nu": "electrons_per_moire_cell", "A": "meV^-1"},
    },
    "cascade_plot_4": {
        "nu_offset": 12.0,
        "model": "THF",
        "T_K": 11.6,
        "strain_pct": 0.15,
        "order": "symmetric",
        "units": {"w": "meV", "nu": "electrons_per_moire_cell", "A": "meV^-1"},
    },
    "cascade_plot_5": {
        "file": "A_tot.csv",
        "nu_offset": 0.0,
        "delimiter": ",",
        "skiprows": 1,
        "model": "THF",
        "T_K": 5.8,
        "strain_pct": 0.0,
        "order": "ordered (K-IVC at nu=0,+-2; K-IVC+VP at nu=+-1)",
        "k_point": "local",
        "units": {"w": "meV", "nu": "electrons_per_moire_cell", "A": "meV^-1"},
    },
    "cascade_plot_6": {
        "file": "Aw_tot.dat",
        "nu_offset": 12.0,
        "model": "THF",
        "T_K": 46.4,
        "strain_pct": 0.0,
        "order": "symmetric",
        "k_point": "local",
        "units": {"w": "meV", "nu": "electrons_per_moire_cell", "A": "meV^-1"},
    },
}

_TEMPERATURE_SPECS: dict[str, dict[str, Any]] = {
    "temperature_plot_1": {
        "file": "aw_10.0.dat",
        "nu": -2.0,
        "occupation": 10.0,
        "model": "THF",
        "strain_pct": 0.0,
        "order": "symmetric",
        "units": {"w": "meV", "T_K": "K", "A": "meV^-1"},
    },
    "temperature_plot_2": {
        "file": "aw_10.5.dat",
        "nu": -1.5,
        "occupation": 10.5,
        "model": "THF",
        "strain_pct": 0.0,
        "order": "symmetric",
        "units": {"w": "meV", "T_K": "K", "A": "meV^-1"},
    },
    "temperature_plot_3": {
        "file": "aw_12.0.dat",
        "nu": 0.0,
        "occupation": 12.0,
        "model": "THF",
        "strain_pct": 0.0,
        "order": "symmetric",
        "units": {"w": "meV", "T_K": "K", "A": "meV^-1"},
    },
}


def qmc_root() -> Path:
    """Return the QMC theory reference directory."""
    return ch_io.data_dir() / "theory" / "qmc"


def list_qmc_cascades() -> list[str]:
    """Return canonical QMC cascade dataset names."""
    return list(_CASCADE_SPECS.keys())


def list_qmc_temperatures() -> list[str]:
    """Return canonical QMC temperature dataset names."""
    return list(_TEMPERATURE_SPECS.keys())


def _dedup_and_sort_axis(
    coords: np.ndarray,
    data: np.ndarray,
    axis: int,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort ``coords`` ascending and average any duplicate coordinates within ``tol``."""
    order = np.argsort(coords, kind="mergesort")
    c_sorted = np.asarray(coords, dtype=float)[order]
    d_sorted = np.take(np.asarray(data, dtype=float), order, axis=axis)

    if len(c_sorted) <= 1 or np.all(np.diff(c_sorted) > tol):
        return c_sorted, d_sorted

    # Group consecutive entries within tol
    groups: list[list[int]] = [[0]]
    for idx in range(1, len(c_sorted)):
        if c_sorted[idx] - c_sorted[groups[-1][0]] <= tol:
            groups[-1].append(idx)
        else:
            groups.append([idx])

    new_coords = np.array([float(np.mean(c_sorted[g])) for g in groups], dtype=float)
    moved = np.moveaxis(d_sorted, axis, 0)
    merged = np.stack([np.mean(moved[g], axis=0) for g in groups], axis=0)
    return new_coords, np.moveaxis(merged, 0, axis)


def _parse_three_col_grid(
    path: Path,
    *,
    col0_offset: float = 0.0,
    delimiter: str | None = None,
    skiprows: int = 0,
    col0_merge_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse a 3-column (x, w, A) CT-QMC table into (w, x, A) with A shaped (n_w, n_x).

    Handles unsorted outer coordinates, duplicate rows, and slight floating-point
    scatter in ``col0`` within a frequency sweep block.
    """
    arr = np.loadtxt(path, delimiter=delimiter, skiprows=skiprows)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"Expected 3-column QMC table in {path}, got shape {arr.shape}")

    x_raw = arr[:, 0] - col0_offset
    w_raw = arr[:, 1]
    a_raw = arr[:, 2]

    # Identify the unique frequency grid cleanly
    w_unique = np.unique(w_raw)
    n_w = len(w_unique)

    # Fast exact path: contiguous frequency blocks of length n_w
    if len(arr) % n_w == 0:
        n_blocks = len(arr) // n_w
        w_mat = w_raw.reshape(n_blocks, n_w)
        if np.allclose(w_mat, w_unique[None, :], rtol=0.0, atol=1e-9):
            x_mat = x_raw.reshape(n_blocks, n_w)
            # Check each block corresponds to a single outer coordinate (allowing tiny float jitter)
            x_span = np.max(x_mat, axis=1) - np.min(x_mat, axis=1)
            if np.all(x_span <= max(col0_merge_tol, 1e-5)):
                x_vals = np.mean(x_mat, axis=1)
                A_mat = a_raw.reshape(n_blocks, n_w).T  # (n_w, n_blocks)
                x_sorted, A_sorted = _dedup_and_sort_axis(x_vals, A_mat, axis=1, tol=col0_merge_tol)
                w_sorted, A_sorted = _dedup_and_sort_axis(w_unique, A_sorted, axis=0, tol=1e-9)
                return w_sorted, x_sorted, A_sorted

    # General fallback: group by rounded x values and map onto w_unique
    x_keys = np.round(x_raw / max(col0_merge_tol, 1e-6)).astype(np.int64)
    unique_keys = np.unique(x_keys)
    w_index = np.searchsorted(w_unique, w_raw)
    A_mat = np.full((n_w, len(unique_keys)), np.nan, dtype=float)
    x_vals = np.empty(len(unique_keys), dtype=float)
    for j, key in enumerate(unique_keys):
        mask = x_keys == key
        x_vals[j] = float(np.mean(x_raw[mask]))
        # Average if multiple values hit the same (w, x) cell
        wi = w_index[mask]
        av = a_raw[mask]
        if len(wi) == len(np.unique(wi)):
            A_mat[wi, j] = av
        else:
            for uwi in np.unique(wi):
                A_mat[uwi, j] = float(np.mean(av[wi == uwi]))

    x_sorted, A_sorted = _dedup_and_sort_axis(x_vals, A_mat, axis=1, tol=col0_merge_tol)
    w_sorted, A_sorted = _dedup_and_sort_axis(w_unique, A_sorted, axis=0, tol=1e-9)
    return w_sorted, x_sorted, A_sorted


def _mirror_particle_hole(w: np.ndarray, nu: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirror a half-range cascade (nu <= 0) via A(w, -nu) = A(-w, nu) to cover [-nu_max, +nu_max]."""
    if not np.allclose(w, -w[::-1], rtol=0.0, atol=1e-7):
        raise ValueError("Cannot mirror QMC cascade: frequency grid w is not symmetric around 0")
    keep_neg_and_zero = nu <= 1e-9
    nu_left = nu[keep_neg_and_zero]
    A_left = A[:, keep_neg_and_zero]

    strictly_neg = nu_left < -1e-9
    nu_right = -nu_left[strictly_neg][::-1]
    A_right = A_left[::-1, strictly_neg][:, ::-1]

    nu_full = np.concatenate([nu_left, nu_right])
    A_full = np.concatenate([A_left, A_right], axis=1)
    return w.copy(), nu_full, A_full


def load_qmc_cascade(
    name: str,
    *,
    point: str = "G",
    mirror: bool = True,
) -> QMCCascade:
    """Load one of Lorenzo Crippa's 6 CT-QMC reference cascades.

    Parameters
    ----------
    name:
        One of ``cascade_plot_1`` .. ``cascade_plot_6`` (also accepts
        ``cascade_plot_4_G`` / ``cascade_plot_4_K`` as aliases).
    point:
        For ``cascade_plot_4``, select momentum point ``"G"`` (Gamma) or ``"K"``.
    mirror:
        For ``cascade_plot_5`` (stored for nu <= 0), mirror ``nu -> -nu, w -> -w``
        to cover ``-2.55 .. +2.55`` when True.

    Returns
    -------
    QMCCascade
        Standardized dataclass with ``A.shape == (len(w), len(nu))``, ``w`` in meV
        sorted strictly ascending, and ``nu`` sorted strictly ascending.
    """
    canonical = name
    if name in ("cascade_plot_4_G", "cascade_plot_4_K"):
        canonical = "cascade_plot_4"
        point = name[-1]

    if canonical not in _CASCADE_SPECS:
        raise ValueError(f"Unknown QMC cascade {name!r}; expected one of {list(_CASCADE_SPECS)}")

    spec = _CASCADE_SPECS[canonical]
    folder = qmc_root() / canonical
    meta: dict[str, Any] = {
        "model": spec["model"],
        "T_K": float(spec["T_K"]),
        "strain_pct": float(spec["strain_pct"]),
        "order": spec["order"],
        "units": dict(spec["units"]),
        "source_dir": str(folder),
    }

    if canonical == "cascade_plot_1":
        w_raw = np.loadtxt(folder / "w.dat")
        nu_raw = np.loadtxt(folder / "nu.dat")
        # cascades_full.dat has shape (len(nu), len(w)) per plot_it.py: contourf(w, nu, data)
        data_nu_w = np.loadtxt(folder / "cascades_full.dat")
        if data_nu_w.shape != (len(nu_raw), len(w_raw)):
            raise ValueError(
                f"cascade_plot_1 shape mismatch: data={data_nu_w.shape}, nu={nu_raw.shape}, w={w_raw.shape}"
            )
        A = data_nu_w.T  # energy-first: (n_w, n_nu)
        w, A = _dedup_and_sort_axis(w_raw, A, axis=0, tol=1e-9)
        nu, A = _dedup_and_sort_axis(nu_raw, A, axis=1, tol=1e-9)
        meta["k_point"] = spec["k_point"]
        meta["mirrored"] = False
        out_name = canonical
    else:
        if canonical == "cascade_plot_4":
            pt = point.upper()
            if pt not in ("G", "K"):
                raise ValueError(f"cascade_plot_4 point must be 'G' or 'K', got {point!r}")
            fpath = folder / f"aw_tot_{pt}.dat"
            meta["k_point"] = pt
            out_name = f"cascade_plot_4_{pt}"
        else:
            fpath = folder / spec["file"]
            meta["k_point"] = spec["k_point"]
            out_name = canonical

        w, nu, A = _parse_three_col_grid(
            fpath,
            col0_offset=float(spec["nu_offset"]),
            delimiter=spec.get("delimiter"),
            skiprows=int(spec.get("skiprows", 0)),
        )

        # cascade_plot_4 stores Im G(k, w) <= 0 rather than A(k, w) = -(1/pi) Im G >= 0.
        if np.nanmax(A) <= 0.0 and np.nanmin(A) < 0.0:
            A = -A
            meta["sign_flipped_from_ImG"] = True
        else:
            meta["sign_flipped_from_ImG"] = False

        if canonical == "cascade_plot_5" and mirror:
            w, nu, A = _mirror_particle_hole(w, nu, A)
            meta["mirrored"] = True
        else:
            meta["mirrored"] = False

    dw = np.diff(w)
    meta["w_uniform"] = bool(np.allclose(dw, dw[0], rtol=1e-3, atol=1e-6)) if len(dw) > 0 else True
    meta["w_range_meV"] = [float(w[0]), float(w[-1])]
    meta["nu_range"] = [float(nu[0]), float(nu[-1])]
    meta["shape"] = [int(A.shape[0]), int(A.shape[1])]
    return QMCCascade(name=out_name, w=w, nu=nu, A=A, meta=meta)


def load_qmc_temperature(name: str) -> QMCTemperature:
    """Load one of the 3 CT-QMC temperature-dependent spectral maps (temperature_plot_1/2/3)."""
    if name not in _TEMPERATURE_SPECS:
        raise ValueError(f"Unknown QMC temperature plot {name!r}; expected one of {list(_TEMPERATURE_SPECS)}")

    spec = _TEMPERATURE_SPECS[name]
    folder = qmc_root() / name
    fpath = folder / spec["file"]
    w, T_K, A = _parse_three_col_grid(fpath, col0_offset=0.0, col0_merge_tol=1e-6)
    if np.nanmax(A) <= 0.0 and np.nanmin(A) < 0.0:
        A = -A

    meta: dict[str, Any] = {
        "model": spec["model"],
        "nu": float(spec["nu"]),
        "occupation": float(spec["occupation"]),
        "strain_pct": float(spec["strain_pct"]),
        "order": spec["order"],
        "units": dict(spec["units"]),
        "source_dir": str(folder),
        "w_range_meV": [float(w[0]), float(w[-1])],
        "T_range_K": [float(T_K[0]), float(T_K[-1])],
        "shape": [int(A.shape[0]), int(A.shape[1])],
    }
    return QMCTemperature(name=name, w=w, T_K=T_K, A=A, nu=float(spec["nu"]), meta=meta)
