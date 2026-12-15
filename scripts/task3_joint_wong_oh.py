"""Task 3 Joint Wong-Oh Hypothesis Testing (Models A-D + Contiguous-Block CV) & Blur Sensitivity.

Tests four nested hypotheses for Wong 2020 (`fig1c_low_res`) and Oh 2021 (`fig1c`),
two measurements on the same Yazdani Device A at different local spots/temperatures:
  Model A: Shared (theta, eps, w0w1), independent microscope nuisances
  Model B: Shared (eps, w0w1), independent local theta & microscope nuisances
  Model C: Shared (w0w1), independent (theta, eps) & microscope nuisances
  Model D: Fully independent (theta, eps, w0w1) & microscope nuisances

Evaluates both:
1. Full-map exact 86-candidate joint loss decomposition (balanced relative & per-pixel NLL).
2. 4-fold contiguous filling-block cross-validation (holding out entire ~1.85 nu contiguous
   sectors to eliminate local pixel correlation leakage) measuring out-of-sample NLL & Pearson r.
3. Blurring-controlled sensitivity ablation (Flaw 3 check: strict vs moderate vs default
   sigma_E / sigma_nu / r_cf ceilings) to test identifiability stability against nuisance saturation.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from mic3.blind_fit import load_experiment_blind
from mic3.forward_fast import (
    CascadeBank,
    _GH_W,
    _GH_X,
    preprocess_observation,
    profile_nll_nb,
    render_multiscale_nb,
)
from mic3.inverse import CascadeInverseSolver, NuisanceConfig, PosteriorCalibration

_BANK: CascadeBank | None = None


def _init_worker() -> None:
    global _BANK
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    _BANK = CascadeBank()


def evaluate_models_abcd(
    wong_cands: list[dict[str, Any]],
    oh_cands: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare nested shared-parameter Models A, B, C, D on Wong & Oh candidate loss tables."""
    w_by = {c["name"]: c for c in wong_cands}
    o_by = {c["name"]: c for c in oh_cands}
    names = sorted(set(w_by) & set(o_by))
    w_min = min(w_by[n]["final_nll"] for n in names)
    o_min = min(o_by[n]["final_nll"] for n in names)

    def rel_w(n: str) -> float:
        return w_by[n]["final_nll"] / w_min

    def rel_o(n: str) -> float:
        return o_by[n]["final_nll"] / o_min

    # Model A: shared (theta, eps, w0w1)
    best_a = min(names, key=lambda n: rel_w(n) + rel_o(n))
    model_a = {
        "shared": ["theta", "eps", "w0w1"],
        "wong_cascade": best_a,
        "oh_cascade": best_a,
        "wong_params": [w_by[best_a]["theta"], w_by[best_a]["eps"], w_by[best_a]["w0w1"]],
        "oh_params": [o_by[best_a]["theta"], o_by[best_a]["eps"], o_by[best_a]["w0w1"]],
        "wong_loss_increase_pct": round((rel_w(best_a) - 1.0) * 100.0, 2),
        "oh_loss_increase_pct": round((rel_o(best_a) - 1.0) * 100.0, 2),
        "joint_rel_loss": round(rel_w(best_a) + rel_o(best_a), 4),
    }

    # Model B: shared (eps, w0w1), independent local theta
    ew_pairs = sorted({(w_by[n]["eps"], w_by[n]["w0w1"]) for n in names})
    best_b = None
    for ep, wv in ew_pairs:
        sub = [n for n in names if abs(w_by[n]["eps"] - ep) < 1e-6 and abs(w_by[n]["w0w1"] - wv) < 1e-6]
        nw = min(sub, key=rel_w)
        no = min(sub, key=rel_o)
        jl = rel_w(nw) + rel_o(no)
        if best_b is None or jl < best_b["joint_rel_loss"]:
            best_b = {
                "shared": ["eps", "w0w1"],
                "shared_eps": ep,
                "shared_w0w1": wv,
                "wong_cascade": nw,
                "oh_cascade": no,
                "wong_params": [w_by[nw]["theta"], ep, wv],
                "oh_params": [o_by[no]["theta"], ep, wv],
                "wong_loss_increase_pct": round((rel_w(nw) - 1.0) * 100.0, 2),
                "oh_loss_increase_pct": round((rel_o(no) - 1.0) * 100.0, 2),
                "joint_rel_loss": round(jl, 4),
            }

    # Model C: shared (w0w1), independent (theta, eps)
    ws = sorted({w_by[n]["w0w1"] for n in names})
    best_c = None
    for wv in ws:
        sub = [n for n in names if abs(w_by[n]["w0w1"] - wv) < 1e-6]
        nw = min(sub, key=rel_w)
        no = min(sub, key=rel_o)
        jl = rel_w(nw) + rel_o(no)
        if best_c is None or jl < best_c["joint_rel_loss"]:
            best_c = {
                "shared": ["w0w1"],
                "shared_w0w1": wv,
                "wong_cascade": nw,
                "oh_cascade": no,
                "wong_params": [w_by[nw]["theta"], w_by[nw]["eps"], wv],
                "oh_params": [o_by[no]["theta"], o_by[no]["eps"], wv],
                "wong_loss_increase_pct": round((rel_w(nw) - 1.0) * 100.0, 2),
                "oh_loss_increase_pct": round((rel_o(no) - 1.0) * 100.0, 2),
                "joint_rel_loss": round(jl, 4),
            }

    # Model D: fully independent
    nw_d = min(names, key=rel_w)
    no_d = min(names, key=rel_o)
    model_d = {
        "shared": [],
        "wong_cascade": nw_d,
        "oh_cascade": no_d,
        "wong_params": [w_by[nw_d]["theta"], w_by[nw_d]["eps"], w_by[nw_d]["w0w1"]],
        "oh_params": [o_by[no_d]["theta"], o_by[no_d]["eps"], o_by[no_d]["w0w1"]],
        "wong_loss_increase_pct": 0.0,
        "oh_loss_increase_pct": 0.0,
        "joint_rel_loss": 2.0,
    }

    # Also report top-5 shared Model A candidates
    top5_a = sorted(names, key=lambda n: rel_w(n) + rel_o(n))[:5]
    top5_a_rows = [
        {
            "cascade": n,
            "theta": w_by[n]["theta"],
            "eps": w_by[n]["eps"],
            "w0w1": w_by[n]["w0w1"],
            "wong_inc_pct": round((rel_w(n) - 1.0) * 100.0, 2),
            "oh_inc_pct": round((rel_o(n) - 1.0) * 100.0, 2),
            "joint_rel_loss": round(rel_w(n) + rel_o(n), 4),
        }
        for n in top5_a
    ]
    return {
        "Model_A_shared_all": model_a,
        "Model_B_shared_eps_w0w1": best_b,
        "Model_C_shared_w0w1": best_c,
        "Model_D_independent": model_d,
        "top5_shared_Model_A": top5_a_rows,
    }


def _eval_heldout_block(
    ent,
    obs: dict,
    bp: dict[str, float],
    val_mask: np.ndarray,
    cfg: NuisanceConfig,
) -> tuple[float, float]:
    """Evaluate frozen training-fit nuisance parameters on a held-out contiguous nu block.

    Computes (per_pixel_nll, warped_pearson_r) on `val_mask` ONLY, without refitting
    any axis/broadening/tau parameter (only optimal per-column positive scale on held-out cols).
    """
    assert _BANK is not None
    Af_b, Ac_b = _BANK.ensure_multiscale(ent)
    bias = obs["bias"]
    gate = obs["gate"]
    Y = obs["Y_corr"]
    L = render_multiscale_nb(
        Af_b, Ac_b, _BANK.sigma_grid, ent.tnu, ent.w0, ent.dw,
        bias, gate,
        bp["V_cnp"], bp["dV_per_nu"], bp["c_nl"], bp["dE0"], bp["gamma_tip"],
        bp["sigma_E_eff"], bp["sigma_nu"], bp["r_cf"], _GH_X, _GH_W, True,
    )
    u = bias / 100.0
    tau = np.exp(bp["tau_b1"] * u + bp["tau_b2"] * u * u)
    M = tau[:, None] * L
    idx = val_mask > 0.5
    Yv = Y[:, idx]
    Mv = M[:, idx]
    floor_var = (cfg.sigma_f * obs["med_y"]) ** 2
    nll = 0.0
    n_pix = Yv.size
    for j in range(Yv.shape[1]):
        yj = Yv[:, j]
        mj = Mv[:, j]
        yp = np.clip(yj, 0.0, None)
        inv_v = 1.0 / ((cfg.sigma_w * yp) ** 2 + floor_var)
        aj = max(0.0, float(np.sum(inv_v * yj * mj) / (np.sum(inv_v * mj * mj) + 1e-12)))
        pred = aj * mj
        var = (cfg.sigma_w * pred) ** 2 + floor_var
        r = (yj - pred) / np.sqrt(var)
        ar = np.abs(r)
        h = np.where(ar <= cfg.huber_delta, 0.5 * r * r, cfg.huber_delta * (ar - 0.5 * cfg.huber_delta))
        nll += float(np.sum(h))

    # Warped Pearson r on held-out contiguous block (column-normalized)
    Y_pos = np.clip(Yv, 0.0, None)
    M_pos = np.clip(Mv, 0.0, None)
    Yn = Y_pos / (Y_pos.mean(axis=0, keepdims=True) + 1e-12)
    Mn = M_pos / (M_pos.mean(axis=0, keepdims=True) + 1e-12)
    yc = (Yn - Yn.mean()).ravel()
    mc = (Mn - Mn.mean()).ravel()
    pr = float(yc @ mc / (np.linalg.norm(yc) * np.linalg.norm(mc) + 1e-12))
    return nll / max(n_pix, 1), pr


def _run_cv_fold_dataset(job: dict[str, Any]) -> dict[str, Any]:
    """Fit top candidate subset on 3 contiguous nu blocks, evaluate on held-out block."""
    assert _BANK is not None
    ds, panel = job["dataset"], job["panel"]
    fold = job["fold"]
    cand_names = job["cand_names"]
    exp = load_experiment_blind(ds, panel)
    nu_nom = (exp["gate"] - exp["v_cnp_nom"]) / exp["dv_nom"]

    # 4 contiguous filling blocks spanning [-3.75, +3.75]
    edges = np.linspace(float(nu_nom.min()) - 1e-6, float(nu_nom.max()) + 1e-6, 5)
    val_mask = ((nu_nom >= edges[fold]) & (nu_nom < edges[fold + 1])).astype(np.float64)
    train_mask = 1.0 - val_mask

    cfg = NuisanceConfig.for_experiment(
        v_cnp_nom=exp["v_cnp_nom"], dv_nom=exp["dv_nom"],
        dv_rel_bound=0.20, de0_bound=8.0, use_setpoint=False,
    )
    obs = preprocess_observation(exp["didv"], exp["bias"], exp["gate"], current=None)
    obs_train = dict(obs, col_weights=obs["col_weights"] * train_mask)
    solver = CascadeInverseSolver(bank=_BANK, k_stage2=len(_BANK.entries), k_stage3=0)

    # Fit only our candidate pool (covers all relevant (theta, eps, w0w1) slices for Models A-D)
    ph_init = (cfg.v_cnp_nom, 0.0)
    axis_starts = solver._coarse_axis_search(obs_train, cfg, ph_init)
    x5_seed = axis_starts[0]

    train_nll_per_pix = {}
    val_nll_per_pix = {}
    val_pearson = {}
    n_train_pix = int(train_mask.sum()) * len(exp["bias"])

    for cname in cand_names:
        ent = _BANK.by_name[cname]
        nll_tr, x8, bg = solver._optimize_candidate(
            ent, obs_train, cfg, x5_seed, smooth_nu=True, maxfev=150, bias_stride=2, n_alt=1,
        )
        bp = {
            "V_cnp": float(x8[0]), "dV_per_nu": float(x8[1]), "c_nl": float(x8[2]),
            "dE0": float(x8[3]), "gamma_tip": float(x8[4]), "sigma_E_eff": float(x8[5]),
            "sigma_nu": float(x8[6]), "r_cf": float(x8[7]),
            "tau_b1": float(bg[0]), "tau_b2": float(bg[1]),
        }
        v_nll, v_r = _eval_heldout_block(ent, obs, bp, val_mask, cfg)
        train_nll_per_pix[cname] = nll_tr / max(n_train_pix, 1)
        val_nll_per_pix[cname] = v_nll
        val_pearson[cname] = v_r

    return {
        "dataset": ds,
        "panel": panel,
        "fold": fold,
        "nu_block": [round(float(edges[fold]), 2), round(float(edges[fold + 1]), 2)],
        "n_val_cols": int(val_mask.sum()),
        "train_nll_per_pix": train_nll_per_pix,
        "val_nll_per_pix": val_nll_per_pix,
        "val_pearson": val_pearson,
    }


def _run_blur_ablation_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run blind fit under controlled blur/nuisance ceilings to test parameter identifiability."""
    assert _BANK is not None
    exp = load_experiment_blind(job["dataset"], job["panel"])
    cfg = NuisanceConfig.for_experiment(
        v_cnp_nom=exp["v_cnp_nom"],
        dv_nom=exp["dv_nom"],
        dv_rel_bound=0.15,
        de0_bound=6.0,
        sigma_e_max=job["sigma_e_max"],
        use_setpoint=False,
    )
    cfg.sigma_nu_max = job["sigma_nu_max"]
    cfg.r_cf_max = job["r_cf_max"]

    solver = CascadeInverseSolver(bank=_BANK, k_stage2=len(_BANK.entries), k_stage3=10)
    res = solver.fit(exp["didv"], exp["bias"], exp["gate"], current=None, cfg=cfg, exact_stage3=False)

    # Reconstruct true final warped Pearson r
    ent = _BANK.by_name[res.map_cascade]
    Af_b, Ac_b = _BANK.ensure_multiscale(ent)
    bp = res.best_params
    L_best = render_multiscale_nb(
        Af_b, Ac_b, _BANK.sigma_grid, ent.tnu, ent.w0, ent.dw,
        exp["bias"], exp["gate"],
        bp["V_cnp"], bp["dV_per_nu"], bp["c_nl"], bp["dE0"], bp["gamma_tip"],
        bp["sigma_E_eff"], bp["sigma_nu"], bp["r_cf"], _GH_X, _GH_W, True,
    )
    u = exp["bias"] / 100.0
    pred = np.exp(bp["tau_b1"] * u + bp["tau_b2"] * u * u)[:, None] * L_best
    Yp = np.clip(exp["didv"], 0.0, None); Pp = np.clip(pred, 0.0, None)
    Yn = Yp / (Yp.mean(0, keepdims=True) + 1e-12); Pn = Pp / (Pp.mean(0, keepdims=True) + 1e-12)
    yc = (Yn - Yn.mean()).ravel(); pc = (Pn - Pn.mean()).ravel()
    warped_r = float(yc @ pc / (np.linalg.norm(yc) * np.linalg.norm(pc) + 1e-12))

    return {
        "label": job["label"],
        "dataset": job["dataset"],
        "panel": job["panel"],
        "regime": job["regime"],
        "bounds": {
            "sigma_E_max": job["sigma_e_max"],
            "sigma_nu_max": job["sigma_nu_max"],
            "r_cf_max": job["r_cf_max"],
        },
        "map_cascade": res.map_cascade,
        "theta": res.theta,
        "eps": res.eps,
        "w0w1": res.w0w1,
        "best_nll": round(res.candidates[0].final_nll, 2),
        "warped_pearson_r": round(warped_r, 4),
        "best_params": {k: round(v, 4) for k, v in bp.items()},
        "top5": [{"name": c.name, "final_nll": round(c.final_nll, 2)} for c in res.candidates[:5]],
    }


def main() -> None:
    out_dir = Path("results/task3")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact full-map Models A-D comparison from stored 86-candidate blind fits
    blind = json.loads((out_dir / "blind_fits.json").read_text())
    wong_rec = next(r for r in blind if r["label"] == "wong2020_fig1c_low_full")
    oh_rec = next(r for r in blind if r["label"] == "oh2021_fig1c_full")
    full_abcd = evaluate_models_abcd(wong_rec["all_candidates"], oh_rec["all_candidates"])
    print("=== Full-Map Joint Wong-Oh Hypothesis Test (Models A-D across all 86 IPT cascades) ===")
    for k in ("Model_A_shared_all", "Model_B_shared_eps_w0w1", "Model_C_shared_w0w1", "Model_D_independent"):
        m = full_abcd[k]
        print(f"  {k:26s}: Wong={m['wong_cascade']:21s} (+{m['wong_loss_increase_pct']:4.1f}%) | "
              f"Oh={m['oh_cascade']:21s} (+{m['oh_loss_increase_pct']:4.1f}%) | joint_rel={m['joint_rel_loss']:.4f}")

    # 2. Contiguous 4-fold filling-block CV for Models A-D
    # Build a representative 24-cascade candidate pool covering all top Wong, top Oh, and all 3 w0w1 slices
    w_top = [c["name"] for c in wong_rec["all_candidates"][:10]]
    o_top = [c["name"] for c in oh_rec["all_candidates"][:10]]
    extra_grid = [
        "th1.04_w0.7_xi10_eps4", "th1.06_w0.7_xi10_eps4", "th1.08_w0.7_xi10_eps4",
        "th1.04_w0.7_xi10_eps6", "th1.06_w0.7_xi10_eps6", "th1.08_w0.7_xi10_eps6",
        "th1.06_w0.7_xi10_eps8", "th1.08_w0.7_xi10_eps8",
        "th1.04_xi10_eps4", "th1.06_xi10_eps4", "th1.08_xi10_eps4",
        "th1.04_xi10_eps6", "th1.06_xi10_eps6", "th1.08_xi10_eps6", "th1.10_xi10_eps6",
        "th1.06_xi10_eps8", "th1.08_xi10_eps8", "th1.10_xi10_eps8",
        "th1.04_w0.9_xi10_eps6", "th1.06_w0.9_xi10_eps6", "th1.08_w0.9_xi10_eps6",
    ]
    cand_pool = sorted(set(w_top + o_top + extra_grid))
    print(f"\n=== Running 4-Fold Contiguous Filling-Block CV on {len(cand_pool)} candidates (Wong + Oh) ===", flush=True)
    cv_jobs = [
        {"dataset": ds, "panel": pan, "fold": f, "cand_names": cand_pool}
        for ds, pan in (("wong2020", "fig1c_low_res"), ("oh2021", "fig1c"))
        for f in range(4)
    ]

    # 3. Blurring-controlled sensitivity ablation (strict vs moderate vs default ceilings)
    blur_regimes = [
        ("strict_blur", 2.5, 0.04, 0.25),
        ("moderate_blur", 4.5, 0.08, 0.40),
        ("default_blur", 7.5, 0.14, 0.60),
    ]
    blur_jobs = [
        {
            "label": f"{ds}_{reg}",
            "dataset": ds,
            "panel": pan,
            "regime": reg,
            "sigma_e_max": se,
            "sigma_nu_max": snu,
            "r_cf_max": rcf,
        }
        for ds, pan in (("wong2020", "fig1c_low_res"), ("oh2021", "fig1c"), ("choi2021natphys", "fig4a"))
        for reg, se, snu, rcf in blur_regimes
    ]

    t0 = time.time()
    cv_raw = []
    blur_raw = []
    with ProcessPoolExecutor(max_workers=9, initializer=_init_worker) as ex:
        f_cv = {ex.submit(_run_cv_fold_dataset, j): j for j in cv_jobs}
        f_bl = {ex.submit(_run_blur_ablation_job, j): j for j in blur_jobs}
        for fut in as_completed(list(f_cv) + list(f_bl)):
            res = fut.result()
            if fut in f_cv:
                cv_raw.append(res)
                print(f"  CV done {res['dataset']} fold {res['fold']} nu={res['nu_block']}", flush=True)
            else:
                blur_raw.append(res)
                print(f"  Blur done {res['label']:28s} -> {res['map_cascade']:22s} r={res['warped_pearson_r']:.3f} "
                      f"(sigE={res['best_params']['sigma_E_eff']:.2f}/{res['bounds']['sigma_E_max']})", flush=True)

    # Aggregate 4-fold contiguous-block CV results for Models A, B, C, D
    bank = CascadeBank()
    meta_c = {n: (bank.by_name[n].theta, bank.by_name[n].eps, bank.by_name[n].w0w1) for n in cand_pool}
    by_df = {(r["dataset"], r["fold"]): r for r in cv_raw}
    cv_models: dict[str, dict[str, list[float]]] = {
        m: {"wong_val_nll": [], "oh_val_nll": [], "wong_val_r": [], "oh_val_r": [], "selected": []}
        for m in ("Model_A_shared_all", "Model_B_shared_eps_w0w1", "Model_C_shared_w0w1", "Model_D_independent")
    }
    for f in range(4):
        rw = by_df[("wong2020", f)]
        ro = by_df[("oh2021", f)]
        w_tr = rw["train_nll_per_pix"]
        o_tr = ro["train_nll_per_pix"]
        w_tr_min = min(w_tr.values())
        o_tr_min = min(o_tr.values())

        def rtw(n: str) -> float: return w_tr[n] / w_tr_min
        def rto(n: str) -> float: return o_tr[n] / o_tr_min

        # Model A
        ca = min(cand_pool, key=lambda n: rtw(n) + rto(n))
        selections = {"Model_A_shared_all": (ca, ca)}

        # Model B
        ew_pairs = sorted({(meta_c[n][1], meta_c[n][2]) for n in cand_pool})
        best_b_pair = None
        best_b_val = 1e9
        for ep, wv in ew_pairs:
            sub = [n for n in cand_pool if abs(meta_c[n][1] - ep) < 1e-6 and abs(meta_c[n][2] - wv) < 1e-6]
            nw = min(sub, key=rtw); no = min(sub, key=rto)
            if rtw(nw) + rto(no) < best_b_val:
                best_b_val = rtw(nw) + rto(no)
                best_b_pair = (nw, no)
        selections["Model_B_shared_eps_w0w1"] = best_b_pair

        # Model C
        ws = sorted({meta_c[n][2] for n in cand_pool})
        best_c_pair = None
        best_c_val = 1e9
        for wv in ws:
            sub = [n for n in cand_pool if abs(meta_c[n][2] - wv) < 1e-6]
            nw = min(sub, key=rtw); no = min(sub, key=rto)
            if rtw(nw) + rto(no) < best_c_val:
                best_c_val = rtw(nw) + rto(no)
                best_c_pair = (nw, no)
        selections["Model_C_shared_w0w1"] = best_c_pair

        # Model D
        selections["Model_D_independent"] = (min(cand_pool, key=rtw), min(cand_pool, key=rto))

        for mname, (nw, no) in selections.items():
            cv_models[mname]["wong_val_nll"].append(rw["val_nll_per_pix"][nw])
            cv_models[mname]["oh_val_nll"].append(ro["val_nll_per_pix"][no])
            cv_models[mname]["wong_val_r"].append(rw["val_pearson"][nw])
            cv_models[mname]["oh_val_r"].append(ro["val_pearson"][no])
            cv_models[mname]["selected"].append({"fold": f, "wong": nw, "oh": no})

    cv_summary = {}
    print("\n=== 4-Fold Contiguous Filling-Block Cross-Validation Summary ===")
    for mname, d in cv_models.items():
        wn = float(np.mean(d["wong_val_nll"]))
        on = float(np.mean(d["oh_val_nll"]))
        wr = float(np.mean(d["wong_val_r"]))
        orr = float(np.mean(d["oh_val_r"]))
        cv_summary[mname] = {
            "mean_wong_val_nll_per_pix": round(wn, 2),
            "mean_oh_val_nll_per_pix": round(on, 2),
            "mean_joint_val_nll_per_pix": round(0.5 * (wn + on), 2),
            "mean_wong_val_r": round(wr, 4),
            "mean_oh_val_r": round(orr, 4),
            "per_fold_selected": d["selected"],
        }
        print(f"  {mname:26s}: Wong val NLL/px={wn:6.2f} (r={wr:.3f}) | Oh val NLL/px={on:6.2f} (r={orr:.3f}) | Joint={0.5*(wn+on):6.2f}")

    blur_raw.sort(key=lambda r: (r["dataset"], r["bounds"]["sigma_E_max"]))
    out = {
        "full_map_models_abcd": full_abcd,
        "contiguous_4fold_cv": cv_summary,
        "blur_sensitivity_ablation": blur_raw,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "joint_wong_oh_and_blur.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved results/task3/joint_wong_oh_and_blur.json ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
