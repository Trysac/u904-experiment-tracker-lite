# experiment-tracker-lite

File-based experiment tracker with a subset of the MLflow fluent API, run search with MLflow filter syntax, and a reproducible static comparison site.

## The Problem
Small ML projects need to record runs, parameters, and metrics to compare results, but running a dedicated tracking server and database introduces unnecessary overhead, while tracking runs in spreadsheets causes drift from the codebase. This library stores runs as plain, atomic JSON and JSONL files that are reviewable in Git, provides MLflow-compatible API calls for easy migration, and builds a static HTML comparison site that is byte-identical when rebuilt from the same store.

## Installation
```bash
pip install "git+https://github.com/Trysac/u904-experiment-tracker-lite"
```

## Usage
```python
import experiment_tracker_lite as mlflow

mlflow.set_tracking_root("./mlruns")
mlflow.set_experiment("mnist")
with mlflow.start_run(run_name="baseline") as run:
    mlflow.log_param("lr", "0.01")
    mlflow.log_metric("acc", 0.92, step=1)
runs = mlflow.search_runs(filter_string="metrics.acc > 0.9 and params.lr = '0.01'")
mlflow.build_site("./site")
```

## Public API Summary
- **Core Functions**: `set_tracking_root`, `set_experiment`, `start_run`, `end_run`, `log_param`, `log_params`, `log_metric`, `log_metrics`, `set_tag`, `log_artifact`, `get_run`, `search_runs`, `build_site`.
- **Errors**: `TrackerError` is raised with the following codes: `invalid_parameter_value`, `resource_does_not_exist`, `invalid_state`, `bad_filter`, `limit_exceeded`.
- **Limits**: Keys (1-250 chars), Params/Tags (<6,000 chars), Filter strings (<1,000 chars), Metrics (<100,000 points), Artifacts (<100 MiB).

## Why not MLflow?
This utility requires no server or database, stores data in human-readable plain files reviewable in Git, and provides MLflow-compatible API calls for easy future migration if the project scales.

## Security
See [docs/SECURITY.md](docs/SECURITY.md).
