"""Driver script to run targeted off-grid tbg-ipt cascades cleanly and pack them into .npz."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from cascade_hunters.params import thf_params, write_params


def write_params_extrapolated(path: Path, theta: float, eps: float, w0w1: float) -> dict:
    """Linearly extrapolate THF parameters beyond [1.00, 1.10] deg from (1.08, 1.10) nodes.

    Explicitly marked as a post-unblinding linear-extrapolation diagnostic.
    """
    if 1.00 - 1e-9 <= theta <= 1.10 + 1e-9:
        return write_params(str(path), theta=theta, eps=eps, w0w1=w0w1)
    p1 = thf_params(1.08, eps, w0w1)["thf"]
    p2 = thf_params(1.10, eps, w0w1)["thf"]
    alpha = (theta - 1.10) / 0.02
    thf = {k: float(p2[k] + alpha * (p2[k] - p1[k])) for k in p2}
    thf["THETA"] = float(theta)
    P = {
        "source": "linear extrapolation beyond 1.10 deg from (1.08, 1.10) THF grid nodes (post-unblinding diagnostic)",
        "point": {"theta": float(theta), "w0w1": float(w0w1), "xi_nm": 10, "eps": float(eps)},
        "extrapolated": True,
        "thf": thf,
    }
    path.write_text(json.dumps(P, indent=1) + "\n")
    return P


def pack_sweep_to_npz(sweep_dir: Path, params_json: dict, out_npz: Path, T_K: float, terms: str) -> dict:
    """Pack tbg-ipt sweep `nu_*.npz` files into the exact `theory/ipt/*.npz` format."""
    files = sorted(sweep_dir.glob("nu_*.npz"))
    rows = []
    for f in files:
        r = np.load(f)
        if not bool(r["converged"]):
            continue
        nu_val = float(f.stem[3:])
        rows.append((nu_val, r))
    if not rows:
        raise RuntimeError(f"No converged points found in {sweep_dir}")
    rows.sort(key=lambda t: t[0])
    w = rows[0][1]["w"]
    nus = np.array([t[0] for t in rows], dtype=np.float64)
    A_f = np.array([-t[1]["Gloc"][:, 8:].imag.sum(1) / np.pi for t in rows], dtype=np.float32)
    A_c = np.array([-t[1]["Gloc"][:, :8].imag.sum(1) / np.pi for t in rows], dtype=np.float32)
    sigma = np.array([t[1]["sig"] for t in rows])
    mu = np.array([float(t[1]["mu"]) for t in rows], dtype=np.float64)
    n_f = np.array([float(t[1]["nf"]) for t in rows], dtype=np.float64)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        w=w,
        nu=nus,
        A_f=A_f,
        A_c=A_c,
        sigma=sigma,
        mu=mu,
        n_f=n_f,
        T_K=float(T_K),
        solver=f"tbg-ipt (real axis, terms={terms})",
        params_json=json.dumps(params_json),
    )
    return {
        "npz": str(out_npz),
        "n_converged": len(rows),
        "n_total": len(files),
        "nu_max": float(nus[-1]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--w0w1", type=float, required=True)
    ap.add_argument("--T", type=float, default=11.6)
    ap.add_argument("--terms", default="lmf")
    ap.add_argument("--nproc", type=int, default=12)
    ap.add_argument("--stop", type=float, default=3.8)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--maxit", type=int, default=180)
    ap.add_argument("--out-root", type=Path, default=Path("runs/offgrid"))
    ap.add_argument("--extrapolate-theta", action="store_true")
    ap.add_argument("--post-unblinding", action="store_true")
    args = ap.parse_args()

    run_dir = args.out_root / args.name
    sweep_dir = run_dir / "sweep"
    run_dir.mkdir(parents=True, exist_ok=True)
    params_path = run_dir / "params.json"
    if args.extrapolate_theta:
        P = write_params_extrapolated(params_path, theta=args.theta, eps=args.eps, w0w1=args.w0w1)
    else:
        P = write_params(str(params_path), theta=args.theta, eps=args.eps, w0w1=args.w0w1)

    env = os.environ.copy()
    env["IPT_NPROC"] = str(args.nproc)
    env["IPT_TERMS"] = args.terms
    env["IPT_PARAMS"] = str(params_path.resolve())
    env["OMP_NUM_THREADS"] = str(args.nproc)
    env["NUMBA_NUM_THREADS"] = str(args.nproc)

    tbg_root = Path(os.environ.get("TBG_IPT_DIR", "data/vendor/tbg-ipt"))
    sweep_py = (tbg_root / "src/sweep.py").resolve()
    if not sweep_py.exists():
        raise FileNotFoundError(
            f"tbg-ipt solver not found at {sweep_py}. Clone https://github.com/omniscale-ai/tbg-ipt "
            "and set TBG_IPT_DIR=/path/to/tbg-ipt."
        )
    cmd = [
        sys.executable,
        str(sweep_py),
        "--start", "0.0",
        "--stop", str(args.stop),
        "--step", str(args.step),
        "--T", str(args.T),
        "--maxit", str(args.maxit),
        "--dir", str(sweep_dir.resolve()),
    ]
    print(f"[offgrid] Starting {args.name}: theta={args.theta}, eps={args.eps}, w0w1={args.w0w1}, T={args.T}K, terms={args.terms}, nproc={args.nproc}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, check=False)
    elapsed = time.time() - t0
    print(f"[offgrid] Sweep {args.name} exited {proc.returncode} in {elapsed/60:.1f} min", flush=True)

    out_npz = Path("results/offgrid") / f"{args.name}.npz"
    info = pack_sweep_to_npz(sweep_dir, P, out_npz, args.T, args.terms)
    info.update(
        name=args.name,
        theta=args.theta,
        eps=args.eps,
        w0w1=args.w0w1,
        T_K=args.T,
        terms=args.terms,
        post_unblinding_diagnostic=bool(args.post_unblinding),
        elapsed_s=round(elapsed, 1),
    )
    (out_npz.with_suffix(".json")).write_text(json.dumps(info, indent=2) + "\n")
    print(f"[offgrid] Packed {info}", flush=True)


if __name__ == "__main__":
    main()
