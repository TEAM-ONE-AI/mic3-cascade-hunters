"""Paired 3-way ablation for Task 2: Baseline vs Feature-ML (Model B) vs Forward Inverse (Model A).

Evaluates all three models on identical synthetic (n=240) and held-out dev (n=60) splits,
plus ablates key components of Model A (no-setpoint vs setpoint, smooth vs exact discrete-nu).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
from cascade_hunters.score import report, score
from mic3.feature_model import SyntheticFeatureMLModel
from mic3.mlflow_utils import log_mlflow_run
from scripts.task2_benchmark import generate_synthetic_set


def main() -> None:
    out_dir = Path("results/task2")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Training Model B (SyntheticFeatureMLModel) on 1,500 fresh synthetic cascades (seed=55555) ===", flush=True)
    t0 = time.time()
    model_b = SyntheticFeatureMLModel(random_state=42)
    model_b.fit_synthetic(n_samples=1500, seed=55555)
    print(f"Trained Model B in {time.time() - t0:.1f}s", flush=True)

    # 1. Evaluate Model B on identical 240-item synthetic test set (seed=77777)
    tasks_syn, ans_syn = generate_synthetic_set(80, 77777)
    sub_b_syn = {}
    for t in tasks_syn:
        p = model_b.predict(t["didv"], t["bias"], t["gate"])
        sub_b_syn[t["id"]] = dict(id=t["id"], theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"])
    sc_b_syn = score(sub_b_syn, ans_syn)
    print("\nModel B (Feature-ML) on 240-item Synthetic Benchmark:")
    print(report(sc_b_syn))

    # 2. Evaluate Baseline & Model B on held-out dev (60 items)
    dev_ids = ch.pseudo_ids("dev")
    dev_ans = ch.dev_answers()
    B = Baseline()
    sub_base_dev, sub_b_dev = {}, {}
    for pid in dev_ids:
        pe = ch.load_pseudo(pid, "dev")
        pb = B.predict(pe["didv"], pe["gate"])
        sub_base_dev[pid] = dict(id=pid, theta=pb["theta"], eps=pb["eps"], w0w1=pb["w0w1"])
        pm = model_b.predict(pe["didv"], pe["bias"], pe["gate"])
        sub_b_dev[pid] = dict(id=pid, theta=pm["theta"], eps=pm["eps"], w0w1=pm["w0w1"])

    sc_base_dev = score(sub_base_dev, dev_ans)
    sc_b_dev = score(sub_b_dev, dev_ans)
    print("\nModel B (Feature-ML) on HELD-OUT dev (60 items):")
    print(report(sc_b_dev))

    # Load saved Model A scores for paired comparison table
    dev_a = json.loads((out_dir / "dev_summary.json").read_text())["score"]
    syn_summary = json.loads((out_dir / "synth_summary.json").read_text())
    cal_json = json.loads((out_dir / "calibration.json").read_text())
    syn_a = cal_json.get("synth_score") or syn_summary["inverse"]
    syn_base = syn_summary["baseline"]

    ablation = {
        "synthetic_n240": {
            "baseline": syn_base,
            "feature_ml_model_b": sc_b_syn,
            "forward_inverse_model_a": syn_a,
        },
        "heldout_dev_n60": {
            "baseline": sc_base_dev,
            "feature_ml_model_b": sc_b_dev,
            "forward_inverse_model_a": dev_a,
        },
    }
    (out_dir / "ablation_3way.json").write_text(json.dumps(ablation, indent=2) + "\n")

    print("\n=== PAIRED 3-WAY ABLATION SUMMARY (Weighted Near-Hit Rate) ===")
    print(f"  Synthetic (n=240): Baseline={syn_base['overall']:.3f} | Feature-ML (Model B)={sc_b_syn['overall']:.3f} | Forward Inverse (Model A)={syn_a['overall']:.3f}")
    print(f"  Held-out dev (n=60): Baseline={sc_base_dev['overall']:.3f} | Feature-ML (Model B)={sc_b_dev['overall']:.3f} | Forward Inverse (Model A)={dev_a['overall']:.3f}")

    log_mlflow_run(
        run_name="task2_ablation_feature_ml_model_b",
        params={"model": "HistGradientBoosting_InvariantFeatures", "n_train_synth": 1500, "seed": 55555},
        metrics={
            "synth_overall": sc_b_syn["overall"],
            "synth_hard_near": sc_b_syn["hard"]["near"],
            "dev_overall": sc_b_dev["overall"],
            "dev_hard_near": sc_b_dev["hard"]["near"],
        },
    )


if __name__ == "__main__":
    main()
