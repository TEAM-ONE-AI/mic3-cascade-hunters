"""Write submissions/task3_real_fits.csv from the saved strictly blind fits (results/task3/blind_fits.json).

One row per real (dataset, panel), using the full-gate-range fit. theta/eps/w0w1 are the maximum-a-posteriori
grid point of the blind fit (86-point IPT grid); the sigmas are the posterior standard deviations.
Sub-fits on the electron or hole side only are left out (they are in blind_fits.json).
`twist_angle_deg` from the authors' meta.json is never read here.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "results/task3/blind_fits.json").read_text())

out = ROOT / "submissions/task3_real_fits.csv"
with out.open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["dataset", "panel", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"])
    for r in rows:
        if r.get("skipped") or r.get("side", "full") != "full":
            continue
        s = r["summary"]
        w.writerow([r["dataset"], r["panel"], s["map_theta"], s["map_eps"], s["map_w0w1"],
                    s["posterior_std_theta"], s["posterior_std_eps"], s["posterior_std_w0w1"]])
print(out)
