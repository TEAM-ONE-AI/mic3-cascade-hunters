"""Weakness 3 & Priority 1: Leak-Free All-Candidate Contiguous-Block CV (86 Grid vs 86+18 Dense Grid).

Eliminates every potential leakage vector from earlier CV:
1. ALL 86 standard grid cascades + ALL blind off-grid cascades (18-point Wong-Oh mini-grid
   + th1.05_w0.8_eps6_T11.6, strictly excluding the post-unblinding 1.13 deg diagnostic)
   are evaluated in EVERY fold — zero full-map pre-filtering.
2. Strictly training-only axis alignment, nuisance fitting, and background tau(V) estimation.
3. Reports TWO zero-refit held-out metrics on identical contiguous ~1.85 nu filling blocks:
   - Normalized-shape RMSE & Pearson r (columns normalized independently to unit mean; zero refit)
   - Frozen-scale amplitude RMSE & Huber NLL/px (using training-set median column scale; zero refit)
4. Explicit per-fold results for Models A, B, C, D comparing the original 86-grid vs the
   augmented 86+18 dense off-grid bank on Wong 2020 (`fig1c_low_res`) and Oh 2021 (`fig1c`).
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from cascade_hunters._pseudoexp import TheoryCascade
from cascade_hunters.io import mirrored
from mic3.blind_fit import load_experiment_blind
from mic3.forward_fast import (
    CascadeBank,
    _GH_W,
    _GH_X,
    preprocess_observation,
    profile_nll_nb,
    render_multiscale_nb,
)
from mic3.inverse import CascadeInverseSolver, NuisanceConfig

if Path("./data/hf_cache").exists():
    os.environ.setdefault("CASCADE_HUNTERS_DATA", "./data/hf_cache")

_BANK: CascadeBank | None = None


def _load_blind_offgrid_cascades() -> list[tuple[dict, TheoryCascade]]:
    """Load all blind off-grid cascades (strictly excluding post-unblinding diagnostics)."""
    out = []
    for p in sorted(Path("results/offgrid").glob("*.npz")):
        meta = json.loads(p.with_suffix(".json").read_text())
        if meta.get("post_unblinding_diagnostic", False):
            continue
        # Restrict to T = 11.6 K cascades for clean apples-to-apples grid augmentation
        if abs(float(meta.get("T_K", 11.6)) - 11.6) > 1e-3:
            continue
        r = np.load(p)
        nu = np.round(r["nu"], 2)
        tc = TheoryCascade(
            r["w"], nu, r["A_f"].astype(float), r["A_c"].astype(float),
            {"name": meta["name"], "T": float(r["T_K"])},
        )
        out.append((meta, mirrored(tc)))
    return out


def _init_worker() -> None:
    global _BANK
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    extra = _load_blind_offgrid_cascades()
    _BANK = CascadeBank(extra_cascades=extra)


def _eval_zero_refit_metrics(
    Y_tr: np.ndarray,
    M_tr: np.ndarray,
    Y_val: np.ndarray,
    M_val: np.ndarray,
    sigma_w: float,
    sigma_f: float,
    med_y: float,
    huber_delta: float,
) -> dict[str, float]:
    """Evaluate strictly zero-refit held-out shape AND frozen-scale amplitude metrics."""
    # 1. Normalized-shape metric (zero held-out parameter fitting)
    Yp = np.clip(Y_val, 0.0, None)
    Mp = np.clip(M_val, 0.0, None)
    Yn = Yp / (Yp.mean(axis=0, keepdims=True) + 1e-12)
    Mn = Mp / (Mp.mean(axis=0, keepdims=True) + 1e-12)
    shape_rmse = float(np.sqrt(np.mean((Yn - Mn) ** 2)))
    yc = (Yn - Yn.mean()).ravel()
    mc = (Mn - Mn.mean()).ravel()
    shape_r = float(yc @ mc / (np.linalg.norm(yc) * np.linalg.norm(mc) + 1e-12))

    # 2. Frozen-scale amplitude metric (compute global scalar scale ONLY on training columns!)
    Ytp = np.clip(Y_tr, 0.0, None)
    Mtp = np.clip(M_tr, 0.0, None)
    tr_col_scales = Ytp.mean(axis=0) / (Mtp.mean(axis=0) + 1e-12)
    a_global = float(np.nanmedian(tr_col_scales))
    pred_frozen = a_global * M_val
    floor_var = (sigma_f * med_y) ** 2
    var_f = (sigma_w * np.clip(pred_frozen, 0.0, None)) ** 2 + floor_var
    rf = (Y_val - pred_frozen) / np.sqrt(var_f)
    arf = np.abs(rf)
    hf = np.where(arf <= huber_delta, 0.5 * rf * rf, huber_delta * (arf - 0.5 * huber_delta))
    frozen_nll_px = float(np.mean(hf))
    frozen_rmse = float(np.sqrt(np.mean((Y_val - pred_frozen) ** 2)) / (med_y + 1e-12))

    return {
        "shape_rmse": round(shape_rmse, 5),
        "shape_r": round(shape_r, 5),
        "frozen_nll_px": round(frozen_nll_px, 4),
        "frozen_rel_rmse": round(frozen_rmse, 5),
    }


def _run_one_fold_all_candidates(job: dict[str, Any]) -> dict[str, Any]:
    """Evaluate EVERY cascade in _BANK (all 86 grid + all 11.6K blind off-grid) on one fold."""
    assert _BANK is not None
    ds, panel, fold = job["dataset"], job["panel"], job["fold"]
    exp = load_experiment_blind(ds, panel)
    bias, gate, didv = exp["bias"], exp["gate"], exp["didv"]
    vc, dv = exp["v_cnp_nom"], exp["dv_nom"]
    nu_nom = (gate - vc) / dv

    edges = np.linspace(float(nu_nom.min()) - 1e-6, float(nu_nom.max()) + 1e-6, 5)
    val_mask = (nu_nom >= edges[fold]) & (nu_nom < edges[fold + 1])
    tr_mask = ~val_mask

    cfg = NuisanceConfig.for_experiment(
        v_cnp_nom=vc, dv_nom=dv, dv_rel_bound=0.20, de0_bound=8.0, use_setpoint=False,
    )
    obs = preprocess_observation(didv, bias, gate, current=None)
    obs_tr = dict(obs, col_weights=obs["col_weights"] * tr_mask.astype(np.float64))
    solver = CascadeInverseSolver(bank=_BANK, k_stage2=len(_BANK.entries), k_stage3=0)

    # Training-only axis initialization (zero validation pixels touched!)
    axis_starts = solver._coarse_axis_search(obs_tr, cfg, (vc, 0.0))
    x5_seed = axis_starts[0]
    n_tr_pix = int(tr_mask.sum()) * len(bias)

    cand_metrics: dict[str, dict[str, Any]] = {}
    for ent in _BANK.entries:
        nll_tr, x8, bg = solver._optimize_candidate(
            ent, obs_tr, cfg, x5_seed, smooth_nu=True, maxfev=130, bias_stride=2, n_alt=1,
        )
        Af_b, Ac_b = _BANK.ensure_multiscale(ent)
        L_full = render_multiscale_nb(
            Af_b, Ac_b, _BANK.sigma_grid, ent.tnu, ent.w0, ent.dw,
            bias, gate,
            float(x8[0]), float(x8[1]), float(x8[2]), float(x8[3]), float(x8[4]),
            float(x8[5]), float(x8[6]), float(x8[7]), _GH_X, _GH_W, True,
        )
        u = bias / 100.0
        M_full = np.exp(bg[0] * u + bg[1] * u * u)[:, None] * L_full
        val_m = _eval_zero_refit_metrics(
            didv[:, tr_mask], M_full[:, tr_mask],
            didv[:, val_mask], M_full[:, val_mask],
            cfg.sigma_w, cfg.sigma_f, obs["med_y"], cfg.huber_delta,
        )
        cand_metrics[ent.name] = {
            "theta": ent.theta,
            "eps": ent.eps,
            "w0w1": ent.w0w1,
            "is_offgrid": ent.name.startswith("offgrid_"),
            "train_nll_px": round(nll_tr / max(n_tr_pix, 1), 4),
            **val_m,
        }

    return {
        "dataset": ds,
        "panel": panel,
        "fold": fold,
        "nu_block": [round(float(edges[fold]), 2), round(float(edges[fold + 1]), 2)],
        "n_val_cols": int(val_mask.sum()),
        "n_candidates": len(cand_metrics),
        "candidates": cand_metrics,
    }


def _aggregate_models_abcd(
    folds_w: list[dict[str, Any]],
    folds_o: list[dict[str, Any]],
    allowed_names: list[str],
) -> dict[str, Any]:
    """Select Models A-D strictly on training-fold losses and evaluate zero-refit held-out metrics."""
    meta = {n: (folds_w[0]["candidates"][n]["theta"], folds_w[0]["candidates"][n]["eps"], folds_w[0]["candidates"][n]["w0w1"]) for n in allowed_names}
    models = ("Model_A_shared_all", "Model_B_shared_eps_w0w1", "Model_C_shared_w0w1", "Model_D_independent")
    per_model: dict[str, list[dict[str, Any]]] = {m: [] for m in models}

    for f in range(4):
        cw = folds_w[f]["candidates"]
        co = folds_o[f]["candidates"]
        w_min = min(cw[n]["train_nll_px"] for n in allowed_names)
        o_min = min(co[n]["train_nll_px"] for n in allowed_names)
        rtw = lambda n: cw[n]["train_nll_px"] / w_min
        rto = lambda n: co[n]["train_nll_px"] / o_min

        # Model A: shared (theta, eps, w0w1)
        ca = min(allowed_names, key=lambda n: rtw(n) + rto(n))
        sels: dict[str, tuple[str, str]] = {"Model_A_shared_all": (ca, ca)}

        # Model B: shared (eps, w0w1)
        ew_pairs = sorted({(meta[n][1], meta[n][2]) for n in allowed_names})
        best_b, best_bv = (ca, ca), 1e9
        for ep, wv in ew_pairs:
            sub = [n for n in allowed_names if abs(meta[n][1] - ep) < 1e-6 and abs(meta[n][2] - wv) < 1e-6]
            nw = min(sub, key=rtw); no = min(sub, key=rto)
            if rtw(nw) + rto(no) < best_bv:
                best_bv = rtw(nw) + rto(no); best_b = (nw, no)
        sels["Model_B_shared_eps_w0w1"] = best_b

        # Model C: shared (w0w1)
        ws = sorted({meta[n][2] for n in allowed_names})
        best_c, best_cv = (ca, ca), 1e9
        for wv in ws:
            sub = [n for n in allowed_names if abs(meta[n][2] - wv) < 1e-6]
            nw = min(sub, key=rtw); no = min(sub, key=rto)
            if rtw(nw) + rto(no) < best_cv:
                best_cv = rtw(nw) + rto(no); best_c = (nw, no)
        sels["Model_C_shared_w0w1"] = best_c

        # Model D: independent
        sels["Model_D_independent"] = (min(allowed_names, key=rtw), min(allowed_names, key=rto))

        for mname, (nw, no) in sels.items():
            per_model[mname].append({
                "fold": f,
                "wong_nu_block": folds_w[f]["nu_block"],
                "oh_nu_block": folds_o[f]["nu_block"],
                "wong_selected": nw,
                "oh_selected": no,
                "wong_shape_rmse": cw[nw]["shape_rmse"],
                "wong_shape_r": cw[nw]["shape_r"],
                "wong_frozen_nll_px": cw[nw]["frozen_nll_px"],
                "oh_shape_rmse": co[no]["shape_rmse"],
                "oh_shape_r": co[no]["shape_r"],
                "oh_frozen_nll_px": co[no]["frozen_nll_px"],
            })

    summary = {}
    for mname, rows in per_model.items():
        summary[mname] = {
            "mean_wong_shape_rmse": round(float(np.mean([r["wong_shape_rmse"] for r in rows])), 4),
            "mean_oh_shape_rmse": round(float(np.mean([r["oh_shape_rmse"] for r in rows])), 4),
            "mean_joint_shape_rmse": round(float(np.mean([0.5 * (r["wong_shape_rmse"] + r["oh_shape_rmse"]) for r in rows])), 4),
            "mean_wong_shape_r": round(float(np.mean([r["wong_shape_r"] for r in rows])), 4),
            "mean_oh_shape_r": round(float(np.mean([r["oh_shape_r"] for r in rows])), 4),
            "mean_joint_shape_r": round(float(np.mean([0.5 * (r["wong_shape_r"] + r["oh_shape_r"]) for r in rows])), 4),
            "mean_wong_frozen_nll_px": round(float(np.mean([r["wong_frozen_nll_px"] for r in rows])), 2),
            "mean_oh_frozen_nll_px": round(float(np.mean([r["oh_frozen_nll_px"] for r in rows])), 2),
            "mean_joint_frozen_nll_px": round(float(np.mean([0.5 * (r["wong_frozen_nll_px"] + r["oh_frozen_nll_px"]) for r in rows])), 2),
            "per_fold": rows,
        }
    return summary


def main() -> None:
    out_dir = Path("results/task3")
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = _load_blind_offgrid_cascades()
    print(f"=== Leak-Free All-Candidate 4-Fold Contiguous CV (86 grid + {len(extra)} blind T=11.6K off-grid) ===", flush=True)
    jobs = [
        {"dataset": ds, "panel": pan, "fold": f}
        for ds, pan in (("wong2020", "fig1c_low_res"), ("oh2021", "fig1c"))
        for f in range(4)
    ]
    t0 = time.time()
    fold_results = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as ex:
        futs = {ex.submit(_run_one_fold_all_candidates, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            fold_results.append(r)
            print(f"  done {r['dataset']:8s} fold {r['fold']} nu={r['nu_block']} ({r['n_candidates']} cands, {time.time()-t0:.1f}s)", flush=True)

    folds_w = sorted([r for r in fold_results if r["dataset"] == "wong2020"], key=lambda r: r["fold"])
    folds_o = sorted([r for r in fold_results if r["dataset"] == "oh2021"], key=lambda r: r["fold"])
    all_names = sorted(folds_w[0]["candidates"].keys())
    grid86_names = [n for n in all_names if not n.startswith("offgrid_")]

    cv_86 = _aggregate_models_abcd(folds_w, folds_o, grid86_names)
    cv_aug = _aggregate_models_abcd(folds_w, folds_o, all_names)

    # Also compute full-map dense landscape on all 86 + off-grid cascades for Wong & Oh!
    bank_full = CascadeBank(extra_cascades=extra)
    from mic3.blind_fit import fit_map_blind
    ew = load_experiment_blind("wong2020", "fig1c_low_res")
    eo = load_experiment_blind("oh2021", "fig1c")
    full_w = fit_map_blind(ew["didv"], ew["bias"], ew["gate"], ew["v_cnp_nom"], ew["dv_nom"], bank_full, label="wong_dense", score_all_86=True)
    full_o = fit_map_blind(eo["didv"], eo["bias"], eo["gate"], eo["v_cnp_nom"], eo["dv_nom"], bank_full, label="oh_dense", score_all_86=True)

    from scripts.task3_joint_wong_oh import evaluate_models_abcd
    full_abcd_86 = evaluate_models_abcd(
        [c for c in full_w["all_candidates"] if not c["name"].startswith("offgrid_")],
        [c for c in full_o["all_candidates"] if not c["name"].startswith("offgrid_")],
    )
    full_abcd_aug = evaluate_models_abcd(full_w["all_candidates"], full_o["all_candidates"])

    print("\n=== FULL-MAP MODELS A-D: 86-Grid vs. Dense 86+Off-Grid ===")
    for tag, d in (("86-Grid", full_abcd_86), (f"Dense ({len(all_names)})", full_abcd_aug)):
        ma = d["Model_A_shared_all"]
        mb = d["Model_B_shared_eps_w0w1"]
        print(f"  [{tag:12s}] Model A: {ma['wong_cascade']:30s} (Wong +{ma['wong_loss_increase_pct']:.1f}%, Oh +{ma['oh_loss_increase_pct']:.1f}%, joint={ma['joint_rel_loss']:.4f})")
        print(f"  [{tag:12s}] Model B: Wong={mb['wong_cascade']:26s} Oh={mb['oh_cascade']:26s} (joint={mb['joint_rel_loss']:.4f})")

    print("\n=== LEAK-FREE 4-FOLD CONTIGUOUS CV (Zero-Refit Normalized-Shape & Frozen-Scale Amplitude) ===")
    for tag, d in (("86-Grid", cv_86), (f"Dense ({len(all_names)})", cv_aug)):
        print(f"\n  --- {tag} ---")
        for m in ("Model_A_shared_all", "Model_B_shared_eps_w0w1", "Model_C_shared_w0w1", "Model_D_independent"):
            r = d[m]
            print(f"    {m:24s}: shape_RMSE={r['mean_joint_shape_rmse']:.4f} (W={r['mean_wong_shape_rmse']:.4f}, O={r['mean_oh_shape_rmse']:.4f}) | "
                  f"shape_r={r['mean_joint_shape_r']:+.3f} (W={r['mean_wong_shape_r']:+.3f}, O={r['mean_oh_shape_r']:+.3f}) | "
                  f"frozen_NLL/px={r['mean_joint_frozen_nll_px']:.2f}")

    out = {
        "n_grid86": len(grid86_names),
        "n_blind_offgrid_11p6K": len(extra),
        "n_total_candidates": len(all_names),
        "full_map_abcd_86": full_abcd_86,
        "full_map_abcd_dense": full_abcd_aug,
        "strict_cv_86": cv_86,
        "strict_cv_dense": cv_aug,
        "full_map_wong_dense_cands": full_w["all_candidates"],
        "full_map_oh_dense_cands": full_o["all_candidates"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "strict_cv_all_candidates.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved results/task3/strict_cv_all_candidates.json ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
