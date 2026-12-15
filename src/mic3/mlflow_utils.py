"""Lightweight HTTP REST client for logging runs to MLflow (stdlib only)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any


def _post(base_url: str, endpoint: str, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/2.0/mlflow/{endpoint.lstrip('/')}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get(base_url: str, endpoint: str, timeout: float = 5.0) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/2.0/mlflow/{endpoint.lstrip('/')}"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def log_mlflow_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    experiment_name: str | None = None,
    tracking_uri: str | None = None,
) -> str | None:
    """Log a completed experiment run to MLflow via REST API.

    Gracefully returns None if the tracking server is unreachable.
    """
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    exp_name = experiment_name or os.environ.get("MLFLOW_EXPERIMENT_NAME", "mic3-cascade-hunters")
    try:
        try:
            exp = _get(uri, f"experiments/get-by-name?experiment_name={exp_name}")
            exp_id = exp["experiment"]["experiment_id"]
        except urllib.error.HTTPError:
            exp = _post(uri, "experiments/create", {"name": exp_name})
            exp_id = exp["experiment_id"]

        now_ms = int(time.time() * 1000)
        run_tags = [{"key": "mlflow.runName", "value": str(run_name)}]
        for k, v in (tags or {}).items():
            run_tags.append({"key": str(k), "value": str(v)})

        created = _post(uri, "runs/create", {
            "experiment_id": exp_id,
            "start_time": now_ms,
            "tags": run_tags,
        })
        run_id = created["run"]["info"]["run_id"]

        param_list = [{"key": str(k), "value": str(v)[:250]} for k, v in params.items()]
        metric_list = [
            {"key": str(k), "value": float(v), "timestamp": now_ms, "step": 0}
            for k, v in metrics.items()
            if v is not None and isinstance(v, (int, float)) and v == v
        ]
        if param_list or metric_list:
            _post(uri, "runs/log-batch", {
                "run_id": run_id,
                "params": param_list,
                "metrics": metric_list,
            })

        _post(uri, "runs/update", {
            "run_id": run_id,
            "status": "FINISHED",
            "end_time": int(time.time() * 1000),
        })
        return run_id
    except Exception:
        return None
