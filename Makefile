BACKEND ?= local
PY ?= uv run python
export MLFLOW_EXPERIMENT_NAME ?= mic3-cascade-hunters
export MLFLOW_TRACKING_URI ?= http://127.0.0.1:5000

.PHONY: test eval run sync-reqs

test:
	uv run pytest -q

eval:
	$(PY) -m mic3.evals.run --output results/eval_summary.json

run:
	@echo "Dispatching cascade-hunters with BACKEND=$(BACKEND) MLFLOW_EXPERIMENT_NAME=$(MLFLOW_EXPERIMENT_NAME)"

sync-reqs:
	uv export --no-hashes --no-dev -o requirements.txt
