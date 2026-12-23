# viewer

A local web console for the artifacts produced by [`mlpipeline`](../mlpipeline) and [`ml_zoo`](../ml_zoo) — the closest thing to pgAdmin for this repo. Browse runs, click through metric tables, preview CSV/JSON/Markdown, look at every plot, and score a row against a saved model without leaving the browser.

No database, no build step, no extra dependencies: FastAPI + hand-written HTML on top of the files already on disk.

## Run it

```bash
# from the project root
python -m viewer                  # http://127.0.0.1:8765
python -m viewer --port 9000      # different port
python -m viewer --root ..        # browse a different checkout
```

It binds to `127.0.0.1` by default. Stop with `Ctrl+C`.

If you installed the package (`pip install -e .`), the same entry point is available as `mlviewer`.

## Pages

| Route | Purpose |
| --- | --- |
| `/` | Dashboard: latest accuracy/F1/ROC-AUC, an Insights panel (trend, best run, weakest class, zoo leaders), recent runs, zoo leaderboard, quick links |
| `/dashboard` | BI-style performance canvas: KPIs, slicers and interactive charts |
| `/api/dashboard` | JSON snapshot powering the canvas (also usable as a Power BI source) |
| `/zoo` | All classification, regression and clustering results with ranking charts, plots and the Markdown report |
| `/data` | Data explorer: profile the bundled datasets (target balance, feature stats, histograms, correlation heatmap); pick one with `?dataset=…` |
| `/pipeline` | Table of every `runs/run_*` directory |
| `/leaderboard` | Runs ranked by accuracy/F1/ROC-AUC/speed/date, artifact-health badges, best run per model, top CV candidates and a client-side CSV export |
| `/pipeline/{run}` | One run: metrics, model card, CV candidates, per-class report with a class-balance chart, importances, plots, config, manifest |
| `/pipeline/{run}/report.md` | Generated Markdown report of the run (downloaded as an attachment) |
| `/pipeline/{run}/model-card.md` | Model card as Markdown: overview, intended use, metrics, classes, features, params, versions |
| `/pipeline/latest` | Redirects to the newest run (`runs/LATEST`) |
| `/compare` | Two runs side by side: metric deltas (Run B − Run A), per-class F1, candidate CV scores, feature-importance changes, config diff; pick runs with `?a=…&b=…` |
| `/compare/report.md` | Markdown report of a comparison, downloaded as an attachment (`?a=…&b=…`) |
| `/importances` | Cross-run feature-importance heatmap: each run rescaled to its own total, top 20 features by peak share, plus raw values |
| `/playground` | Score a single row against a run's saved `model.joblib` (blank fields are imputed), prefill dataset medians, download the result JSON, and run a ±10% sensitivity probe |
| `POST /predict` | In-memory prediction behind the playground form; no files are written |
| `/batch` | Batch scoring: pick a run and a CSV on disk, preview predictions, download the scored CSV |
| `POST /batch-predict` | In-memory batch scoring behind the batch form; max 10,000 rows per request |
| `/search` | One query across runs, model candidates, zoo algorithms and files (`?q=…`) |
| `/api/runs` | JSON list of runs (same fields as the pipeline table) |
| `/api/runs/{run}` | JSON detail for one run: metrics, manifest and model-bundle metadata |
| `/api/predict` | JSON prediction API: `{"run": …, "features": {name: number}}` |
| `/api/zoo` | JSON mirror of `ml_zoo/output/results.json` |
| `/artifacts` | Folder browser from the project root with a client-side name filter |
| `/artifacts/{path}` | Folder listing or inline file preview (CSV table, JSON, rendered Markdown, text, image) |
| `/files/{path}` | Raw bytes (image sources, downloads) |

Artifacts are discovered on every request, so new runs or a regenerated `ml_zoo/output` show up on refresh. Press `/` anywhere (outside a form field) to jump to the top-bar search.

## Dashboard insights

The `/` dashboard opens with an **Insights** panel: latest accuracy and its move versus the previous run (or "flat"), the best run overall, the weakest per-class F1 in the latest run, and the leading classifier/regressor/clusterer from the zoo — each linking through to the leaderboard, run detail or zoo.

## Compare runs

`/compare` defaults to the two newest runs and renders four comparison panels:

- **Metric comparison:** accuracy, F1, precision, recall, ROC-AUC, test rows, candidate count and training time, with the delta and a green/red direction marker.
- **Per-class F1:** class-by-class deltas for both runs.
- **Candidate CV scores:** union of grid-search candidates with each run's best CV score.
- **Feature importance changes:** features present in both runs' `feature_importances.csv`, ranked by absolute change (top 10), so a re-train's shifting drivers are visible.
- **Config differences:** a unified diff of `config.yaml` (Run A → Run B); identical configs collapse to a one-line note.

**Download comparison.md** in the "Open runs" panel produces the same metric, per-class, candidate and importance tables as Markdown for sharing.

Swap runs with the two selects in the header; the page reloads with `?a=…&b=…`, so comparisons are linkable. The pipeline page links here via "compare runs →".

## Leaderboard

`/leaderboard` ranks every run on one metric (`accuracy` by default; `f1`, `roc_auc`, `elapsed` or `created` via `?sort=`) and adds two cross-run views:

- **Artifact health:** each run shows how many of the six expected files exist (`metrics.json`, `manifest.json`, `model.joblib`, `config.yaml`, `confusion_matrix.png`, `roc_curve.png`) with the missing names listed — green/amber/red.
- **Best run per model:** the highest-accuracy run for each selected model, so model families can be compared without scanning the full list.
- **Best CV candidates:** the strongest grid-search scores from every run manifest, top 12.

**Export CSV** downloads the ranked rows (rank, run, model, sort metric, accuracy/F1/ROC-AUC, elapsed, health, created) entirely in the browser.

## Feature importances across runs

`/importances` puts the newest six runs' `feature_importances.csv` side by side. Every run is rescaled to its own total, so differently scaled models are comparable; the heatmap shows the share each feature takes, the darkest cell per column is that run's dominant feature, and the table repeats the raw values plus a mean share across runs.

## Markdown previews

`.md` files in the artifact browser (READMEs, `report.md`) are rendered by a small escape-first renderer in [`markdown.py`](markdown.py): headings, emphasis, inline code, fenced blocks, lists, blockquotes, pipe tables and links. Everything is HTML-escaped before markup is generated, and links are limited to http(s), mailto and relative targets, so project files cannot inject script.

## Data explorer

`/data` profiles the three bundled scikit-learn datasets the project trains on (`breast_cancer`, `diabetes`, `iris`):

- **KPI cards:** rows, features, target levels (or target range for the regression set) and the dataset note.
- **Target:** class-balance bars for classification/clustering sets, a target histogram for the regression set.
- **Feature summary:** mean, standard deviation, min and max for every column.
- **Feature distributions:** mini histograms for the six most variable features.
- **Correlation heatmap:** Pearson matrix of the ten most variable features, blue for positive and red for negative, with exact coefficients on hover.
- **Target correlation:** signed bars of each feature's Pearson r against the (numeric) target, ranked by absolute strength.

Everything is computed in memory from `sklearn.datasets`; the zoo section headers link here for their dataset.

## Run report

`/pipeline/{run}/report.md` builds a Markdown report from the run's artifacts — summary, test metrics, per-class table, grid-search candidates, top feature importances and library versions — and serves it as a download. `/pipeline/{run}/model-card.md` is a card-style companion: overview, intended use, test metrics, classes, feature list, tuned hyperparameters and library versions. Both are linked from the run toolbar.

## Prediction playground

`/playground` loads a run's `model.joblib` (the bundle written by `mlpipeline train`) and renders one input per `feature_names` entry. Type values, leave any field blank, and submit: the form posts to `POST /predict`, which builds a one-row DataFrame and calls the saved pipeline's `predict` / `predict_proba` in memory. Blank fields become `NaN` and are filled by the pipeline's imputer, so a partial row still scores. The result panel shows the predicted class label (mapped through `class_names`) and a probability bar per class. A **Sensitivity** panel then probes every filled feature at ±10% and ranks the biggest percentage-point shifts in the predicted-class probability — a quick local, model-agnostic explanation. **Load dataset medians** fills every field that matches a column of the run's bundled dataset (names are normalized, so `mean_radius` matches `mean radius`) for a realistic starting row, and **Download result JSON** saves the run, inputs, label, probabilities and sensitivity payload. Parse errors are reported inline with the offending field name; nothing is persisted.

## Batch scoring

`/batch` scores a CSV that is already on disk. Pick a run (any with a `model.joblib`) and a path (a datalist lists every `.csv`/`.tsv` in the project), then submit: feature columns are checked, rows are scored in memory (up to 10,000 per request), and the page shows row/confidence KPIs, a predicted-label distribution, a 15-row preview, and a **Download predictions CSV** button that builds the full scored file client-side. Missing columns and bad paths are reported inline; `..` traversal is refused by `safe_target`.

## JSON API

- `POST /api/predict` takes `{"run": "run_…", "features": {"name": value, …}}` and returns `{"run", "model", "label", "prediction", "probabilities": [{"class", "probability"}]}`. Missing or blank features are imputed; non-numeric values return `400`; an unknown run returns `404`.
- `GET /api/runs/{run}` returns the run's `metrics`, full `manifest` and bundle metadata (`model_name`, `feature_names`, `class_names`, `best_params`, `trained_at`).
- `GET /api/runs`, `GET /api/zoo` and `GET /api/dashboard` remain available for tabular consumers.

## Global search

`/search` (also the search box in the top bar) matches a query against four sources: pipeline run ids, models and datasets; grid-search candidate names in each run manifest; zoo algorithm names; and filenames on disk (depth-limited, hidden folders skipped, capped at 80 hits). Results are grouped into panels and link straight to the run page, zoo, or artifact preview.

## BI-style dashboard

`/dashboard` is a Power BI-like canvas built into the console — no external service or license:

- **KPI cards:** latest test accuracy (with a sparkline across runs), best classifier, best regressor (R²), best clustering (silhouette).
- **Task slicer:** All / Classification / Regression / Clustering / Runs; the choice is kept in the URL hash.
- **Model filter:** substring filter applied to the classifier, regressor and clusterer visuals at once.
- **Run slicer:** pick any pipeline run; the CV model-selection bars and the highlighted run in the trend chart follow it. Clicking a trend point also selects that run.
- **Metric slicers:** switch the classifier chart between accuracy / F1 / ROC-AUC and the regression chart between R² / RMSE / MAE.
- **Cross-filtering:** click a bar, scatter point, cluster bubble or scorecard row to select a model — every other visual dims to match, and a chip in the slicer bar clears the selection.
- **Sortable scorecard:** full classifier table with click-to-sort headers, a "best" badge and **Export CSV** of the filtered/sorted rows (client-side blob, no server round-trip).
- **Visuals:** algorithm leaderboard bars, accuracy-vs-fit-time scatter (log time axis), model-selection CV bars per run, run-metric trend lines, and a silhouette-vs-ARI cluster map whose bubbles grow with the number of clusters.

Charts are inline SVG rendered by a small vanilla-JS function set, so the page works offline and has no chart-library dependency. Tooltips are a floating HTML element (hover any mark), every visual has an empty state, and all visuals follow the slicers and cross-filter selection.

### Use it from Power BI Desktop

The built-in canvas needs nothing else, but if you want a real `.pbix`:

1. Keep the viewer running (`python -m viewer`).
2. Power BI Desktop → **Get Data → Web** → `http://127.0.0.1:8765/api/dashboard` (authentication: Anonymous).
3. Expand the JSON record and click **Into Table** for `runs`, `candidates`, `classification.results`, `regression.results` and `clustering.results`. Expand the `results` lists into rows, then build your report.
4. If the Web connector refuses localhost, click **Download JSON** on the dashboard and use **Get Data → JSON** on the saved file.

The payload is a flat, JSON-safe snapshot (`generated_at`, `latest`, `runs` — each run carries its own `candidates` — plus the latest run's `candidates` and one section per task with `dataset`, `mode`, `best_model`, `results`), so it maps cleanly onto Power Query.

## Safety

- Read-only on disk: the non-GET routes (`POST /predict`, `POST /api/predict`, `POST /batch-predict`) load a model bundle and score rows in memory without writing anything; the batch download is generated client-side.
- Binds to localhost by default.
- Every path is resolved against the project root and rejected if it escapes (`safe_target` in [`data.py`](data.py)); symlink/`..` traversal returns `404`.
- Hidden folders, virtualenvs, `__pycache__` and `*.egg-info` are not listed.
- CSV previews show at most 100 rows; text previews stop at 200 KB.

## Tests

```bash
pytest tests/test_viewer.py
```

The suite builds a miniature project (one run with a real `model.joblib`, zoo results, sample CSVs, plots) in a temp directory and exercises every route — prediction, sensitivity, batch scoring, JSON APIs and the generated report — plus 404s, error paths, empty states and path-traversal rejection.

## Layout

```
viewer/
  app.py       # FastAPI factory, routes, page builders
  data.py      # run/artifact discovery, CSV/JSON previews, safe paths
  html.py      # escaping helpers, tables, panels, inline CSS layout
  markdown.py  # escape-first Markdown renderer for .md previews
  __main__.py  # python -m viewer
tests/test_viewer.py
```
