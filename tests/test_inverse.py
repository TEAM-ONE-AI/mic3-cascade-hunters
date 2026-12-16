"""Unit and known-answer physics tests for the forward-model inverse solver."""

from __future__ import annotations

import os
import numpy as np
import pytest

import cascade_hunters as ch
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
from mic3.blind_fit import load_experiment_blind
from mic3.forward_fast import (
    CascadeBank,
    _GH_W,
    _GH_X,
    _setpoint_scales_nb,
    effective_sigma_e,
    render_multiscale_nb,
)
from mic3.inverse import CascadeInverseSolver

from pathlib import Path

if Path("./data/hf_cache").exists():
    os.environ.setdefault("CASCADE_HUNTERS_DATA", "./data/hf_cache")


@pytest.fixture(scope="module")
def bank() -> CascadeBank:
    return CascadeBank()


def test_exact_forward_matches_make_pseudo_to_machine_precision(bank: CascadeBank):
    name = "th1.06_xi10_eps6"
    tc = ch.load_theory(name, mirror=True)
    rng = np.random.default_rng(101)
    p = params_for(PROFILES["mixed"], LEVELS["medium"], rng, jitter=(0.9, 1.1))
    pe = make_pseudo(tc, p, Grid.like("wong2020-low"), rng, max_nu_gap=0.151, noise=False)

    ent = bank.by_name[name]
    L = bank.render_exact_broadened(
        ent, pe["bias"], pe["gate"],
        p["V_cnp"], p["dV_per_nu"], p["c_nl"], p["dE0"], p["gamma_tip"],
        p["T_exp"], p["V_mod"], p["sigma_E"], p["sigma_nu"], p["r_cf"],
        smooth_nu=False,
    )
    V = pe["bias"]
    tau = np.clip(np.exp(p["kappa"] * V / 100.0) * (1.0 + p["c1"] * V + p["c2"] * V ** 2), 1e-3, None)
    g_raw = tau[:, None] * L
    sc = _setpoint_scales_nb(g_raw, V, p["V_set"], p["I_set"])
    didv = g_raw * sc[None, :]
    rel_err = float(np.linalg.norm(didv - pe["didv"]) / np.linalg.norm(pe["didv"]))
    assert rel_err < 1e-12


def test_multiscale_gaussian_approx_accurate(bank: CascadeBank):
    name = "th1.04_w0.7_xi10_eps8"
    tc = ch.load_theory(name, mirror=True)
    rng = np.random.default_rng(202)
    p = params_for(PROFILES["warm-broad"], LEVELS["hard"], rng, jitter=(0.9, 1.1))
    pe = make_pseudo(tc, p, Grid.like("wong2020-low"), rng, max_nu_gap=0.151, noise=False)

    ent = bank.by_name[name]
    Af_b, Ac_b = bank.ensure_multiscale(ent)
    sig_eff = effective_sigma_e(p["T_exp"], p["V_mod"], p["sigma_E"])
    L = render_multiscale_nb(
        Af_b, Ac_b, bank.sigma_grid, ent.tnu, ent.w0, ent.dw,
        pe["bias"], pe["gate"],
        p["V_cnp"], p["dV_per_nu"], p["c_nl"], p["dE0"], p["gamma_tip"],
        sig_eff, p["sigma_nu"], p["r_cf"], _GH_X, _GH_W, False,
    )
    V = pe["bias"]
    g_raw = L
    sc = _setpoint_scales_nb(g_raw, V, p["V_set"], p["I_set"])
    didv = g_raw * sc[None, :]
    rel_err = float(np.linalg.norm(didv - pe["didv"]) / np.linalg.norm(pe["didv"]))
    assert rel_err < 0.025


def test_known_answer_hard_miscalibrated_recovery(bank: CascadeBank):
    name = "th1.04_xi10_eps6"
    tc = ch.load_theory(name, mirror=True)
    rng = np.random.default_rng(303)
    p = params_for(PROFILES["mixed"], LEVELS["hard"], rng, jitter=(0.9, 1.1))
    pe = make_pseudo(tc, p, Grid.like("wong2020-low"), rng, max_nu_gap=0.151, noise=True)

    solver = CascadeInverseSolver(bank=bank, k_stage2=10, k_stage3=6)
    res = solver.fit(pe["didv"], pe["bias"], pe["gate"], current=pe["current"], level="hard")
    assert res.map_cascade == name
    assert abs(res.theta - 1.04) < 1e-6
    assert abs(res.eps - 6.0) < 1e-6
    assert abs(res.w0w1 - 0.8) < 1e-6
    # Verify physical nuisance recovery (sign and magnitude)
    assert abs(res.best_params["dV_per_nu"] - p["dV_per_nu"]) < 0.15
    assert abs(res.best_params["V_cnp"] - p["V_cnp"]) < 0.35
    assert abs(res.best_params["gamma_tip"] - p["gamma_tip"]) < 0.35
    assert res.theta_sigma > 0 and res.eps_sigma > 0 and res.w0w1_sigma > 0


def test_blind_loader_exposes_no_twist_angle():
    data = load_experiment_blind("wong2020", "fig1c_low_res")
    assert "twist_angle_deg" not in data
    assert all("twist" not in k.lower() for k in data.keys())
    assert data["didv"].shape == (len(data["bias"]), len(data["gate"]))
    assert abs(data["dv_nom"] - 9.48) < 0.2
