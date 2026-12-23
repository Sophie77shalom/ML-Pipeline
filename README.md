# mlpipeline

Config-driven, end-to-end tabular classification pipeline: **ingest → preprocess → tune → train → evaluate → export → serve**, runnable on a bundled dataset with zero setup beyond the dependencies.

```
bundled dataset / CSV
        │
        ▼
  stratified split ──► train set ──► GridSearchCV (median impute → scale → model)
        │                                   │
        │                                   ▼
        │                            best CV model
        ▼                                   │
     test set ──────────────────────────────┴──► metrics, plots, report, model bundle
                                                        │
                                          ┌─────────────┴─────────────┐
                                          ▼                           ▼
                                     batch predict               HTTP API (/predict)
```

The training and serving paths share the same scikit-learn `Pipeline`, so preprocessing can't drift between training and inference.

## Requirements

- Python 3.10+
- Dependencies: `pip install -r requirements-dev.txt` (runtime-only: `pip install -r requirements.txt`)

## Quickstart

```bash
pip install -r requirements-dev.txt
python -m mlpipeline train
```

The default config trains on scikit-learn's bundled breast-cancer dataset (569 rows, 30 features, binary target) and logs something like:

```
Loaded dataset 'breast_cancer': 569 rows, 30 features, 2 classes
Split: 455 train / 114 test
Tuning logistic_regression (4 parameter combinations x 5 folds)
...
Selected model: logistic_regression
Test metrics: accuracy=0.9825 f1=0.9861 roc_auc=0.9954
Artifacts written to runs\run_YYYYMMDD-HHMMSS in 35.3s
```

Every run writes to `runs/run_<timestamp>/` and updates `runs/LATEST`:

| Artifact | Contents |
| --- | --- |
| `model.joblib` | Fitted pipeline bundle (pipeline, feature names, class names, params, metrics) |
| `metrics.json` | Test accuracy / precision / recall / F1 / ROC-AUC + per-class report |
| `manifest.json` | Provenance: dataset stats, candidate model scores, library versions, runtime |
| `classification_report.txt` | Human-readable per-class precision/recall/F1 |
| `confusion_matrix.png` | Test-set confusion matrix |
| `roc_curve.png` | ROC curve(s), one-vs-rest for multiclass |
| `feature_importances.csv` | Native importances or mean absolute coefficients, sorted |
| `config.yaml` | Exact config snapshot used for the run |

`runs/` is gitignored; artifacts are disposable outputs, not source.

## Browse the project locally (pgAdmin-style)

`viewer/` is a local web console over everything the projects generate — runs, metric tables, plots, zoo results, source and configs. It reads artifacts from disk, and its prediction playground scores a row against a saved model in memory.

```bash
python -m viewer                  # http://127.0.0.1:8765
python -m viewer --port 9000      # or choose a port
```

| Page | Contents |
| --- | --- |
| `/` | Dashboard: latest accuracy / F1 / ROC-AUC, insights (trend, best run, weakest class, zoo leaders), recent runs, zoo leaderboard |
| `/dashboard` | BI-style canvas: KPI sparkline, task/model/run slicers, cross-filtering charts, sortable scorecard with CSV export |
| `/zoo` | Every classifier, regressor and clusterer with ranking charts and plots |
| `/data` | Data explorer: target balance, feature stats, histograms, feature and target correlation charts |
| `/pipeline` | All `runs/run_*` directories; `/pipeline/latest` follows `runs/LATEST` |
| `/leaderboard` | Runs ranked by metric with artifact-health badges, best run per model, best CV candidates and CSV export |
| `/pipeline/{run}` | Metrics, model card, CV candidates, per-class report with class-balance chart, importances, plots, config, manifest |
| `/pipeline/{run}/report.md` | Generated Markdown report, downloaded as an attachment |
| `/pipeline/{run}/model-card.md` | Downloadable model card: overview, intended use, metrics, classes, features, hyperparameters |
| `/compare` | Two runs side by side: metric deltas, per-class F1, candidate CV scores, feature-importance changes, config diff; `/compare/report.md` downloads it |
| `/importances` | Cross-run feature-importance heatmap, each run rescaled to its own total |
| `/playground` | Score one row against a run's saved `model.joblib`; blanks are imputed, dataset medians prefill the form, result JSON downloads, plus a ±10% sensitivity probe |
| `/batch` | Score a CSV on disk, preview predictions and download the scored file |
| `/search` | Search runs, models, zoo algorithms and files in one query |
| `/artifacts` | Folder browser with name filter and inline CSV table, JSON, rendered Markdown and image previews |

It binds to `127.0.0.1`, reads artifacts from disk, refuses paths outside the project root, and re-reads the disk on every request — regenerate a run or the zoo output and just refresh. The only non-GET routes are `POST /predict`, `POST /api/predict` and `POST /batch-predict`, which score rows in memory and write nothing. JSON endpoints: `/api/runs`, `/api/runs/{run}`, `/api/predict`, `/api/zoo` and `/api/dashboard`. Press `/` to jump to search. See [`viewer/README.md`](viewer/README.md).

For a real Power BI report, the BI page's **Download JSON** button (or `/api/dashboard`) gives a flat snapshot you can load in Power BI Desktop via **Get Data → JSON**; [`viewer/README.md`](viewer/README.md) has the Web-connector steps.

## Inference

### Batch CSV

```bash
python -m mlpipeline predict --input features.csv
# writes features_predictions.csv with `prediction` and `confidence` columns
```

The input CSV must contain every training feature column (extra columns are passed through). `--model` accepts a `model.joblib` path or a run directory; otherwise the latest run is used.

### HTTP API

```bash
python -m mlpipeline serve --port 8000
```

| Endpoint | Description |
| --- | --- |
| `GET /health` | Liveness probe → `{"status": "ok"}` |
| `GET /metadata` | Feature names, classes, class names, test metrics |
| `POST /predict` | Score one or more feature dicts |

```bash
curl http://127.0.0.1:8000/metadata

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"instances": [{"mean_radius": 14.2, "mean_texture": 20.1, "...": "all 30 features required"}]}'
```

Response:

```json
{
  "predictions": [0],
  "probabilities": [[0.99999999, 6.1e-9]]
}
```

Instances are validated: missing features → `422`, unknown features → `422`, empty `instances` → `400`. Feature names come from the bundle, so `/metadata` is the authoritative schema.

## Configuration

`configs/default.yaml`:

```yaml
seed: 42
output_dir: runs

data:
  source: bundled          # bundled | csv
  dataset: breast_cancer   # breast_cancer | iris | wine | digits
  csv_path: null           # required when source: csv
  target_column: target
  test_size: 0.2

training:
  models:
    - logistic_regression
    - random_forest
    - gradient_boosting
  cv_folds: 5
  scoring: roc_auc
  n_jobs: -1

serve:
  host: 127.0.0.1
  port: 8000
```

Using your own CSV:

```yaml
data:
  source: csv
  csv_path: data/churn.csv
  target_column: churned
```

The target must have at least two classes and feature columns must be numeric; the preprocessing step median-imputes missing values. Categorical encoding is intentionally out of scope — add an encoder to `build_pipeline` in [`mlpipeline/train.py`](mlpipeline/train.py) if needed.

Model selection: each model in `training.models` is tuned with `GridSearchCV` (stratified K-fold) on the training split only. The candidate with the highest mean CV `scoring` is refit on the full training split and evaluated once on the held-out test set.

## Project layout

```
mlpipeline/
  config.py     # dataclass config + YAML loading/validation
  data.py       # bundled dataset / CSV ingestion + validation
  train.py      # split, tuning, selection, artifact export
  evaluate.py   # metrics, plots, report, feature importances
  predict.py    # batch CSV scoring
  serve.py      # FastAPI app
  cli.py        # train / predict / serve commands
configs/default.yaml
viewer/         # local workbench UI (python -m viewer)
tests/test_pipeline.py
tests/test_viewer.py
```

## Tests

```bash
pytest
```

The suite trains a small model in a temp directory, checks all artifacts, and exercises the API (health, metadata, predict, validation errors). The viewer tests build a miniature project and cover every route, empty states and path-traversal rejection. It takes a few seconds.

## Extending

- **New estimator:** add a case in `_model_space` ([`mlpipeline/train.py`](mlpipeline/train.py)) and add its name to `training.models`.
- **New dataset:** add a loader to `BUNDLED_DATASETS` ([`mlpipeline/data.py`](mlpipeline/data.py)) or point `data.csv_path` at a CSV.
- **Extra preprocessing:** insert steps into `build_pipeline`; the fitted bundle and API pick them up automatically.
