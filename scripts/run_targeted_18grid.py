"""Compute all 18 points of the targeted Wong-Oh off-grid tbg-ipt mini-grid.

Targeted parameter grid (T = 11.6 K, IPT_TERMS = lmf):
  theta in {1.04, 1.06, 1.08} deg
  eps   in {4.5, 5.0, 5.5}
  w0/w1 in {0.70, 0.75}

Skips any cascade whose packed `.npz` already exists under `results/offgrid/`.
Runs at most `--max-parallel` (default 2) cascades concurrently with `--nproc`
(default 12) threads each so labcl retains >=40 free cores for labmates.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

GRID_THETAS = (1.04, 1.06, 1.08)
GRID_EPS = (4.5, 5.0, 5.5)
GRID_W0W1 = (0.7, 0.75)


def cascade_name(theta: float, w0w1: float, eps: float, T: float = 11.6) -> str:
    eps_s = f"{eps:g}"
    w_s = f"{w0w1:g}"
    return f"offgrid_th{theta:.2f}_w{w_s}_eps{eps_s}_T{T:g}"


def _run_one(item: tuple[float, float, float, float, int]) -> tuple[str, int, float]:
    theta, w0w1, eps, T, nproc = item
    name = cascade_name(theta, w0w1, eps, T)
    out_npz = Path("results/offgrid") / f"{name}.npz"
    if out_npz.exists():
        return name, 0, 0.0
    t0 = time.time()
    cmd = [
        sys.executable,
        "scripts/run_offgrid_ipt.py",
        "--name", name,
        "--theta", str(theta),
        "--eps", str(eps),
        "--w0w1", str(w0w1),
        "--T", str(T),
        "--nproc", str(nproc),
    ]
    proc = subprocess.run(cmd, check=False)
    return name, proc.returncode, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-parallel", type=int, default=2)
    ap.add_argument("--nproc", type=int, default=12)
    ap.add_argument("--T", type=float, default=11.6)
    args = ap.parse_args()

    jobs = [
        (t, w, e, args.T, args.nproc)
        for t in GRID_THETAS
        for w in GRID_W0W1
        for e in GRID_EPS
    ]
    pending = [j for j in jobs if not (Path("results/offgrid") / f"{cascade_name(j[0], j[1], j[2], j[3])}.npz").exists()]
    print(f"Targeted 18-point off-grid mini-grid: {len(jobs) - len(pending)}/{len(jobs)} already done, "
          f"{len(pending)} to compute (max_parallel={args.max_parallel}, nproc={args.nproc}).", flush=True)

    if not pending:
        print("All 18 points already computed!")
        return

    t_all = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.max_parallel) as ex:
        futs = {ex.submit(_run_one, j): j for j in pending}
        for fut in as_completed(futs):
            name, rc, dt = fut.result()
            done += 1
            print(f"  [{done}/{len(pending)}] {name}: rc={rc} ({dt/60:.1f} min, total {(time.time()-t_all)/60:.1f} min)", flush=True)
    print(f"Finished all {len(pending)} targeted off-grid cascades in {(time.time()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
