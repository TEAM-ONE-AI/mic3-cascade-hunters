"""Priority 2 & Weakness 4: Controlled Feature-Driving Ablations & Minimal Physical Corrections CV.

1. Full-map objective masking ablations on Wong 2020, Oh 2021, Choi 2021, and CT-QMC:
   - `full`             : Full map reference
   - `no_pinning_4mev`  : Mask |V| <= 4 mV (test importance of zero-bias pinning)
   - `no_resets`        : Mask |nu - k| <= 0.25 around integers k=-3..3 (test importance of resets)
   - `no_high_energy`   : Mask |V| > 25 mV (test importance of high-energy Hubbard branches)
   - `electron_only`    : Fit nu >= 0 only
   - `hole_only`        : Fit nu <= 0 only
2. Pinning threshold sensitivity sweep: tol_mev in {2, 3, 4, 5, 6} meV across QMC, IPT, and STM.
3. Minimal physically motivated model extensions evaluated STRICTLY on 4-fold contiguous
   filling-block CV (zero held-out refitting of shape parameters; normalized-shape RMSE & Pearson r):
   - `base_symmetric`       : Standard symmetric IPT forward model
   - `plus_ph_strain`       : +1 param (separate dE0 for nu > 0 vs nu < 0: Delta_strain)
   - `plus_strain_pseudogap`: +3 params (Delta_strain + constrained zero-bias suppression
                              1 - alpha_gap * exp(-0.5 * (V / w_gap)^2), alpha in [0, 0.75])
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

import cascade_hunters as ch
from mic3.blind_fit import load_experiment_blind
from mic3.features import extract_pinned_windows
from mic3.forward_fast import (
    CascadeBank,
    _GH_W,
    _GH_X,
    preprocess_observation,
    profile_nll_nb,
    render_multiscale_nb,
)
from mic3.inverse import CascadeInverseSolver, NuisanceConfig
from mic3.qmc import load_qmc_cascade

if Path("./data/hf_cache").exists():
    os.environ.setdefault("CASCADE_HUNTERS_DATA", "./data/hf_cache")
_BANK: CascadeBank | None = None


def _init_worker() -> None:
    global _BANK
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    _BANK = CascadeBank()


def _load_target(kind: str, spec: Any) -> dict[str, Any]:
    if kind == "experiment":
        return load_experiment_blind(*spec)
    qc = load_qmc_cascade(spec)
    sel_w = np.abs(qc.w) <= 75.0
    sel_n = (qc.nu >= -3.75) & (qc.nu <= 3.75)
    w, nu = qc.w[sel_w][::2], qc.nu[sel_n][::3]
    A = qc.A[np.ix_(sel_w, sel_n)][::2, ::3]
    return {
        "bias": np.ascontiguousarray(w, dtype=np.float64),
        "gate": np.ascontiguousarray(nu, dtype=np.float64),
        "didv": np.ascontiguousarray(A, dtype=np.float64),
        "v_cnp_nom": 0.0,
        "dv_nom": 1.0,
    }


def _run_mask_ablation_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run all-86-cascade blind fit under a controlled energy/filling mask."""
    assert _BANK is not None
    data = _load_target(job["kind"], job["spec"])
    bias = data["bias"]
    gate = data["gate"]
    didv = data["didv"]
    vc = data["v_cnp_nom"]
    dv = data["dv_nom"]
    nu_nom = (gate - vc) / dv
    ablation = job["ablation"]

    bias_mask = np.ones(len(bias), dtype=bool)
    col_mask = np.ones(len(gate), dtype=np.float64)

    if ablation == "no_pinning_4mev":
        bias_mask = np.abs(bias) > 4.0
    elif ablation == "no_high_energy":
        bias_mask = np.abs(bias) <= 25.0
    elif ablation == "no_resets":
        dist_int = np.abs(nu_nom - np.round(nu_nom))
        col_mask = (dist_int > 0.25).astype(np.float64)
    elif ablation == "electron_only":
        col_mask = (nu_nom >= -0.05).astype(np.float64)
    elif ablation == "hole_only":
        col_mask = (nu_nom <= 0.05).astype(np.float64)

    bias_m = np.ascontiguousarray(bias[bias_mask], dtype=np.float64)
    didv_m = np.ascontiguousarray(didv[bias_mask, :], dtype=np.float64)

    cfg = NuisanceConfig.for_experiment(
        v_cnp_nom=vc, dv_nom=dv, dv_rel_bound=0.20, de0_bound=8.0, use_setpoint=False,
    )
    solver = CascadeInverseSolver(bank=_BANK, k_stage2=len(_BANK.entries), k_stage3=8)
    res = solver.fit(didv_m, bias_m, gate, current=None, cfg=cfg, col_mask=col_mask, exact_stage3=False)

    # Top-5 + posterior mean across all 86 cascades
    nlls = np.array([c.final_nll for c in res.candidates])
    lw = -0.5 * 25.0 * np.log((nlls + 1e-6) / (nlls.min() + 1e-6))
    lw -= lw.max(); w = np.exp(lw); w /= w.sum()
    t_m = float(np.sum(w * np.array([c.theta for c in res.candidates])))
    e_m = float(np.sum(w * np.array([c.eps for c in res.candidates])))
    w_m = float(np.sum(w * np.array([c.w0w1 for c in res.candidates])))

    return {
        "target": job["target"],
        "ablation": ablation,
        "n_bias_used": int(bias_mask.sum()),
        "n_cols_used": int(col_mask.sum()),
        "map_cascade": res.map_cascade,
        "map_theta": res.theta,
        "map_eps": res.eps,
        "map_w0w1": res.w0w1,
        "mean_theta": round(t_m, 4),
        "mean_eps": round(e_m, 3),
        "mean_w0w1": round(w_m, 4),
        "best_nll": round(res.candidates[0].final_nll, 2),
        "top3": [c.name for c in res.candidates[:3]],
    }


def run_pinning_threshold_sweep() -> dict[str, Any]:
    """Sweep pinning tolerance tol_mev in {2, 3, 4, 5, 6} meV to verify feature robustness."""
    tols = [2.0, 3.0, 4.0, 5.0, 6.0]
    q2 = load_qmc_cascade("cascade_plot_2")
    th6 = ch.load_theory("th1.06_xi10_eps6", mirror=True)
    ew = load_experiment_blind("wong2020", "fig1c_low_res")
    eo = load_experiment_blind("oh2021", "fig1c")
    ec = load_experiment_blind("choi2021natphys", "fig4a")

    sources = [
        ("qmc_cascade_plot_2", q2.A, q2.w, q2.nu),
        ("ipt_th1.06_eps6", (th6.Af + th6.Ac).T, th6.w, th6.nu),
        ("wong2020_fig1c_low", ew["didv"], ew["bias"], (ew["gate"] - ew["v_cnp_nom"]) / ew["dv_nom"]),
        ("oh2021_fig1c", eo["didv"], eo["bias"], (eo["gate"] - eo["v_cnp_nom"]) / eo["dv_nom"]),
        ("choi2021_fig4a", ec["didv"], ec["bias"], (ec["gate"] - ec["v_cnp_nom"]) / ec["dv_nom"]),
    ]
    out: dict[str, Any] = {"tolerances_meV": tols, "series": {}}
    for name, M, E, nu in sources:
        out["series"][name] = []
        for tol in tols:
            pw = extract_pinned_windows(M, E, nu, tol_mev=tol, emax=min(60.0, float(np.max(np.abs(E)))))
            out["series"][name].append({
                "tol_meV": tol,
                "pinned_fraction": pw["pinned_fraction"],
                "mean_inner_width_interp_nu": pw["mean_inner_window_width_interp"],
            })
    return out


def _eval_normalized_shape(Y: np.ndarray, M: np.ndarray) -> tuple[float, float]:
    """Zero-refit held-out validation metrics: column-normalized RMSE and Pearson r."""
    Yp = np.clip(Y, 0.0, None)
    Mp = np.clip(M, 0.0, None)
    Yn = Yp / (Yp.mean(axis=0, keepdims=True) + 1e-12)
    Mn = Mp / (Mp.mean(axis=0, keepdims=True) + 1e-12)
    rmse = float(np.sqrt(np.mean((Yn - Mn) ** 2)))
    yc = (Yn - Yn.mean()).ravel()
    mc = (Mn - Mn.mean()).ravel()
    pr = float(yc @ mc / (np.linalg.norm(yc) * np.linalg.norm(mc) + 1e-12))
    return rmse, pr


def _render_extended(
    ent, bank: CascadeBank, bias: np.ndarray, gate: np.ndarray,
    x: np.ndarray, mode: str,
) -> np.ndarray:
    """Render standard or minimally extended physical forward model.

    x[:8] = (v_cnp, dv, c_nl, de0_pos, gamma_tip, sigma_e, sigma_nu, r_cf)
    mode == 'base_symmetric': standard forward model (de0_neg = de0_pos)
    mode == 'plus_ph_strain': x[8] = de0_neg (separate hole-side bias shift Delta_strain)
    mode == 'plus_strain_pseudogap': x[8] = de0_neg, x[9] = alpha_gap in [0, 0.75], x[10] = w_gap in [2, 10] meV
    """
    Af_b, Ac_b = bank.ensure_multiscale(ent)
    v_cnp, dv, c_nl, de0_p, gam, sig_e, sig_nu, r_cf = [float(v) for v in x[:8]]

    if mode == "base_symmetric":
        L = render_multiscale_nb(
            Af_b, Ac_b, bank.sigma_grid, ent.tnu, ent.w0, ent.dw,
            bias, gate, v_cnp, dv, c_nl, de0_p, gam, sig_e, sig_nu, r_cf,
            _GH_X, _GH_W, True,
        )
        return L

    # Separate electron (gate >= v_cnp) vs hole (gate < v_cnp) bias shift Delta_strain
    de0_n = float(x[8])
    L_pos = render_multiscale_nb(
        Af_b, Ac_b, bank.sigma_grid, ent.tnu, ent.w0, ent.dw,
        bias, gate, v_cnp, dv, c_nl, de0_p, gam, sig_e, sig_nu, r_cf,
        _GH_X, _GH_W, True,
    )
    L_neg = render_multiscale_nb(
        Af_b, Ac_b, bank.sigma_grid, ent.tnu, ent.w0, ent.dw,
        bias, gate, v_cnp, dv, c_nl, de0_n, gam, sig_e, sig_nu, r_cf,
        _GH_X, _GH_W, True,
    )
    # Smooth sigmoid blend across CNP (width ~ 0.15 nu) so optimization is smooth
    nu_est = (gate - v_cnp) / max(abs(dv), 1e-3)
    w_pos = 1.0 / (1.0 + np.exp(-nu_est / 0.15))
    L = L_pos * w_pos[None, :] + L_neg * (1.0 - w_pos)[None, :]

    if mode == "plus_strain_pseudogap":
        alpha_gap = float(x[9])
        w_gap = float(x[10])
        # Constrained low-energy pseudogap suppression centered at V = 0 (K-IVC / correlated gap)
        sup = 1.0 - alpha_gap * np.exp(-0.5 * (bias / w_gap) ** 2)
        L = L * sup[:, None]
    return L


def _run_minimal_physics_cv_job(job: dict[str, Any]) -> dict[str, Any]:
    """Evaluate minimal physical extensions on 4-fold contiguous CV (zero held-out refitting!)."""
    assert _BANK is not None
    ds, pan, cname = job["dataset"], job["panel"], job["cascade"]
    exp = load_experiment_blind(ds, pan)
    bias, gate, didv = exp["bias"], exp["gate"], exp["didv"]
    vc, dv = exp["v_cnp_nom"], exp["dv_nom"]
    nu_nom = (gate - vc) / dv
    ent = _BANK.by_name[cname]
    obs = preprocess_observation(didv, bias, gate, current=None)
    cfg = NuisanceConfig.for_experiment(v_cnp_nom=vc, dv_nom=dv, dv_rel_bound=0.18, de0_bound=8.0, use_setpoint=False)

    edges = np.linspace(float(nu_nom.min()) - 1e-6, float(nu_nom.max()) + 1e-6, 5)
    modes = ["base_symmetric", "plus_ph_strain", "plus_strain_pseudogap"]
    out: dict[str, Any] = {"dataset": ds, "panel": pan, "cascade": cname, "modes": {}}

    base_bounds = [
        (vc - cfg.v_cnp_bound, vc + cfg.v_cnp_bound),
        (dv * (1.0 - cfg.dv_rel_bound), dv * (1.0 + cfg.dv_rel_bound)),
        (-cfg.c_nl_bound, cfg.c_nl_bound),
        (-cfg.de0_bound, cfg.de0_bound),
        (-cfg.gamma_bound, cfg.gamma_bound),
        (0.0, 7.5),
        (0.0, 0.14),
        (0.0, 0.60),
    ]

    for mode in modes:
        fold_rows = []
        for f in range(4):
            val_mask = (nu_nom >= edges[f]) & (nu_nom < edges[f + 1])
            tr_w = (~val_mask).astype(np.float64) * obs["col_weights"]
            bounds = list(base_bounds)
            x0 = [vc, dv, 0.0, 0.0, 0.0, 4.0, 0.05, 0.20]
            if mode in ("plus_ph_strain", "plus_strain_pseudogap"):
                bounds.append((-cfg.de0_bound, cfg.de0_bound))
                x0.append(0.0)
            if mode == "plus_strain_pseudogap":
                bounds.append((0.0, 0.75))
                bounds.append((2.0, 10.0))
                x0.extend([0.35, 5.0])

            def obj(x: np.ndarray) -> float:
                L = _render_extended(ent, _BANK, bias, gate, x, mode)
                nll, _, _ = profile_nll_nb(
                    obs["Y_corr"], L, bias, tr_w, False, -75.0, -0.55,
                    cfg.sigma_w, cfg.sigma_f, obs["med_y"],
                    cfg.b1_prior_sd, cfg.b2_prior_sd, cfg.huber_delta, 1,
                )
                return float(nll)

            res = minimize(obj, np.array(x0), method="Powell", bounds=bounds, options={"maxfev": 220, "ftol": 2e-3})
            x_opt = np.asarray(res.x, dtype=np.float64)
            L_opt = _render_extended(ent, _BANK, bias, gate, x_opt, mode)
            # Get training-only tau(V)
            _, b1, b2 = profile_nll_nb(
                obs["Y_corr"], L_opt, bias, tr_w, False, -75.0, -0.55,
                cfg.sigma_w, cfg.sigma_f, obs["med_y"],
                cfg.b1_prior_sd, cfg.b2_prior_sd, cfg.huber_delta, 2,
            )
            u = bias / 100.0
            M_opt = np.exp(b1 * u + b2 * u * u)[:, None] * L_opt
            tr_rmse, tr_r = _eval_normalized_shape(didv[:, ~val_mask], M_opt[:, ~val_mask])
            va_rmse, va_r = _eval_normalized_shape(didv[:, val_mask], M_opt[:, val_mask])
            fold_rows.append({
                "fold": f,
                "nu_block": [round(float(edges[f]), 2), round(float(edges[f + 1]), 2)],
                "train_rmse": round(tr_rmse, 4),
                "train_r": round(tr_r, 4),
                "val_rmse": round(va_rmse, 4),
                "val_r": round(va_r, 4),
                "extra_params": [round(float(v), 3) for v in x_opt[8:]],
            })
        out["modes"][mode] = {
            "mean_train_rmse": round(float(np.mean([r["train_rmse"] for r in fold_rows])), 4),
            "mean_train_r": round(float(np.mean([r["train_r"] for r in fold_rows])), 4),
            "mean_val_rmse": round(float(np.mean([r["val_rmse"] for r in fold_rows])), 4),
            "mean_val_r": round(float(np.mean([r["val_r"] for r in fold_rows])), 4),
            "folds": fold_rows,
        }
    return out


def main() -> None:
    out_dir = Path("results/task3")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Pinning threshold sensitivity sweep (instant)
    print("=== 1. Pinning Threshold Sensitivity Sweep (2..6 meV) ===", flush=True)
    pin_sweep = run_pinning_threshold_sweep()
    for sname, rows in pin_sweep["series"].items():
        vals = ", ".join(f"{r['tol_meV']:.0f}meV:{r['pinned_fraction']:.2f}" for r in rows)
        print(f"  {sname:20s}: {vals}")

    # 2. Controlled full-map feature ablations + 3. Minimal physical extensions CV (in parallel)
    ablation_targets = [
        ("wong2020_fig1c", "experiment", ("wong2020", "fig1c_low_res")),
        ("oh2021_fig1c", "experiment", ("oh2021", "fig1c")),
        ("choi2021_fig4a", "experiment", ("choi2021natphys", "fig4a")),
        ("qmc_plot2", "qmc", "cascade_plot_2"),
    ]
    ablations = ["full", "no_pinning_4mev", "no_resets", "no_high_energy", "electron_only", "hole_only"]
    mask_jobs = [
        {"target": tn, "kind": kd, "spec": sp, "ablation": ab}
        for tn, kd, sp in ablation_targets
        for ab in ablations
    ]
    ext_jobs = [
        {"dataset": "wong2020", "panel": "fig1c_low_res", "cascade": "th1.06_w0.7_xi10_eps4"},
        {"dataset": "oh2021", "panel": "fig1c", "cascade": "th1.08_w0.7_xi10_eps6"},
        {"dataset": "choi2021natphys", "panel": "fig4a", "cascade": "th1.02_w0.7_xi10_eps8"},
    ]

    print(f"\n=== 2 & 3. Running {len(mask_jobs)} feature-masking ablations + {len(ext_jobs)} minimal-physics CV jobs (workers=10) ===", flush=True)
    mask_results = []
    ext_results = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as ex:
        fm = {ex.submit(_run_mask_ablation_job, j): j for j in mask_jobs}
        fe = {ex.submit(_run_minimal_physics_cv_job, j): j for j in ext_jobs}
        for fut in as_completed(list(fm) + list(fe)):
            r = fut.result()
            if fut in fm:
                mask_results.append(r)
                print(f"  Mask [{r['target']:14s} / {r['ablation']:15s}] -> {r['map_cascade']:22s} "
                      f"(mean th={r['mean_theta']:.3f}, eps={r['mean_eps']:.1f}, w={r['mean_w0w1']:.2f})", flush=True)
            else:
                ext_results.append(r)
                print(f"  PhysCV [{r['dataset']}/{r['panel']}]:", flush=True)
                for mname, md in r["modes"].items():
                    print(f"      {mname:22s}: val_RMSE={md['mean_val_rmse']:.4f}, val_r={md['mean_val_r']:.4f} "
                          f"(train_r={md['mean_train_r']:.4f})", flush=True)

    mask_results.sort(key=lambda r: (r["target"], ablations.index(r["ablation"])))
    out = {
        "pinning_threshold_sweep": pin_sweep,
        "feature_mask_ablations": mask_results,
        "minimal_physics_extensions_cv": ext_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "feature_ablations_and_extensions.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved results/task3/feature_ablations_and_extensions.json ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
