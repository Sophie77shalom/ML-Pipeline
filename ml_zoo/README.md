# ml_zoo

A small, runnable tour of classic machine-learning algorithms: **11 classifiers, 10 regressors, 4 clustering methods, and PCA** — all in plain scikit-learn on datasets that ship with the library.

"All algorithms" here means one representative per major classic family. Deep learning architectures (CNNs, transformers), reinforcement learning, recommenders, and time-series models are out of scope.

## Quickstart

```bash
cd ml_zoo
pip install -r requirements-dev.txt
python -m zoo                  # holdout evaluation of everything
python -m zoo list             # browse the registered algorithms
pytest
```

The default run takes a few seconds and prints comparison tables, a Markdown report, and plots:

```
CLASSIFICATION - breast_cancer (75/25 holdout, standardized features)
algorithm                     accuracy  f1     roc_auc  fit_seconds
----------------------------  --------  -----  -------  -----------
logistic_regression           0.986     0.989  0.998    0.023
linear_discriminant_analysis  0.951     0.962  0.994    0.014
...
Best model by accuracy: logistic_regression
```

### Useful modes

```bash
python -m zoo classification --cv 5                      # mean/std over 5 stratified folds
python -m zoo classification --only logistic_regression  # benchmark a subset
python -m zoo regression --only ridge,huber
python -m zoo clustering --only k_means,dbscan
```

`--cv` switches metrics to cross-validation means with standard-deviation columns; plots still use a model refit on the training split. `--only` requires a specific task (it is rejected for `all`).

## What a run produces

Everything lands in `output/` (gitignored):

| Artifact | Contents |
| --- | --- |
| `report.md` | Markdown report with all tables and embedded plots |
| `results.json` | Full metrics payload, including `columns` and `plots` metadata |
| `confusion_matrices.png` | One test-set confusion matrix per classifier |
| `roc_curves.png` | All classifier ROC curves overlaid with AUCs |
| `feature_importance.png` | Permutation importance for the best classifier |
| `regression_predictions.png` | Predicted-vs-actual for the top four regressors |
| `clusters.png` | True species plus every clustering result in PCA space |

## Results snapshot

Seed 42, 75/25 split, standardized features:

```
CLASSIFICATION - breast_cancer
algorithm                     accuracy  f1     roc_auc  fit_seconds
logistic_regression           0.986     0.989  0.998    0.023
linear_discriminant_analysis  0.951     0.962  0.994    0.014
k_nearest_neighbors           0.979     0.984  0.984    0.003
gaussian_naive_bayes          0.937     0.951  0.988    0.007
decision_tree                 0.944     0.956  0.938    0.019
random_forest                 0.958     0.967  0.995    1.312
extra_trees                   0.965     0.972  0.995    0.940
adaboost                      0.965     0.973  0.991    0.277
gradient_boosting             0.958     0.967  0.992    0.894
support_vector_machine        0.979     0.983  0.997    0.012
neural_network_mlp            0.965     0.972  0.996    1.287

REGRESSION - diabetes
algorithm               rmse    mae     r2     fit_seconds
linear_regression       53.370  41.549  0.485  0.004
ridge                   53.318  41.507  0.486  0.004
elastic_net             53.124  41.469  0.490  0.005
huber                   53.523  41.412  0.482  0.027
k_nearest_neighbors     56.080  43.016  0.431  0.003
decision_tree           59.652  46.770  0.357  0.004
random_forest           53.976  43.158  0.473  1.019
gradient_boosting       56.533  44.257  0.422  0.218
support_vector_machine  67.179  57.020  0.184  0.019
neural_network_mlp      56.450  44.736  0.424  4.942

CLUSTERING - iris
algorithm         clusters  noise  silhouette  adjusted_rand_index
k_means           3         0      0.460       0.620
gaussian_mixture  3         0      0.475       0.516
dbscan            2         4      0.598       0.552
agglomerative     3         0      0.447       0.615

PCA: 2 components explain 95.8% of variance
```

Five-fold sample (`python -m zoo classification --cv 5 --only logistic_regression,random_forest,extra_trees`):

```
algorithm            accuracy  accuracy_std  f1     f1_std  roc_auc  roc_auc_std
logistic_regression  0.977     0.012         0.982  0.009   0.994    0.006
random_forest        0.961     0.022         0.970  0.017   0.989    0.011
extra_trees          0.972     0.015         0.978  0.012   0.993    0.006
```

These are baseline hyperparameters — not tuned results. That is the point: see how far each family gets before tuning.

## What each algorithm does

### Supervised — classification

| Algorithm | Idea | Good at / watch out for |
| --- | --- | --- |
| Logistic regression | Weighted sum of features squashed into a probability | Strong linear baseline; needs scaling; linear boundaries only |
| Linear discriminant analysis | Projects onto class-separating directions under shared covariance | Very fast, few assumptions beyond Gaussians; linear like logistic regression |
| k-Nearest Neighbors | Vote of the k closest training points | No training cost; slow prediction; sensitive to scaling and irrelevant features |
| Gaussian Naive Bayes | Per-class Gaussian likelihoods, features assumed independent | Very fast; strong on text-like data; independence assumption often wrong |
| Decision tree | Greedy axis-aligned splits | Interpretable; unstable and overfits when deep |
| Random forest | Bagged trees on random feature subsets | Robust default; larger and slower; less interpretable |
| Extra trees | Random forest with randomized split thresholds | Faster to fit, slightly more bias, strong variance reduction |
| AdaBoost | Reweights misclassified samples while adding weak trees | Simple boosting; sensitive to label noise and outliers |
| Gradient boosting | Trees fitted sequentially to residual errors | Often top accuracy on tabular data; needs tuning; can overfit small data |
| Support vector machine | Maximum-margin boundary, kernel trick for curves | Effective in high dimensions; scaling matters; no native probabilities |
| Neural network (MLP) | Layers of weighted sums + nonlinearities | Flexible; needs scaling and tuning; data-hungry relative to the others |

### Supervised — regression

The same families in regression form: linear regression, ridge (L2), elastic net (L1 + L2), Huber (robust to outliers), k-NN, decision tree, random forest, gradient boosting, SVR (kernel regression), and MLP regressor. Differences are the loss and the output: a continuous value instead of a class.

### Unsupervised

| Algorithm | Idea | Evaluation |
| --- | --- | --- |
| K-means | Alternate assigning points to the nearest centroid and recomputing centroids | Silhouette; assumes roughly spherical, equal-sized clusters; k must be chosen |
| Gaussian mixture | Fit k Gaussian distributions and assign points probabilistically | Silhouette/ARI on hard labels; handles elliptical clusters; needs k |
| DBSCAN | Grow clusters from dense regions; isolated points become noise | Silhouette on non-noise points; no k needed; struggles with varying density |
| Agglomerative | Repeatedly merge the two closest clusters | Silhouette; yields a hierarchy if you keep merging |
| PCA | Rotate onto orthogonal directions of maximum variance | Explained variance ratio; linear dimensionality reduction |

On iris, K-means and agglomerative recover the species well (ARI ≈ 0.62), the Gaussian mixture lands between the species overlap (ARI ≈ 0.52), and DBSCAN merges the overlapping species while marking four outliers as noise — a realistic reminder that unsupervised clusters rarely match labels exactly.

## Code examples

Setup shared by the supervised snippets:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
```

### Classification

```python
from sklearn.linear_model import LogisticRegression

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
model.fit(X_train, y_train)
print(model.score(X_test, y_test), model.predict_proba(X_test[:1]))
```

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
```

```python
from sklearn.neighbors import KNeighborsClassifier

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
```

```python
from sklearn.naive_bayes import GaussianNB

model = make_pipeline(StandardScaler(), GaussianNB())
```

```python
from sklearn.tree import DecisionTreeClassifier

model = make_pipeline(StandardScaler(), DecisionTreeClassifier(max_depth=4, random_state=42))
```

```python
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier

RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1)
AdaBoostClassifier(random_state=42)
```

```python
from sklearn.ensemble import GradientBoostingClassifier

model = make_pipeline(StandardScaler(), GradientBoostingClassifier(random_state=42))
```

```python
from sklearn.svm import SVC

model = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=42))
# ROC-AUC from model.decision_function(X_test) instead of predict_proba
```

```python
from sklearn.neural_network import MLPClassifier

model = make_pipeline(
    StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), max_iter=2000, random_state=42)
)
```

### Regression

```python
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
```

```python
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
model.fit(X_train, y_train)
print(r2_score(y_test, model.predict(X_test)))
```

Swap the estimator for any of:

```python
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

LinearRegression()
ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000)
HuberRegressor(max_iter=1000)
KNeighborsRegressor(n_neighbors=5)
DecisionTreeRegressor(max_depth=4, random_state=42)
RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
GradientBoostingRegressor(random_state=42)
SVR(kernel="rbf")
MLPRegressor(hidden_layer_sizes=(64,), max_iter=3000, early_stopping=True, random_state=42)
```

### Clustering and PCA

```python
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

X = StandardScaler().fit_transform(load_iris().data)

kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)
gmm = GaussianMixture(n_components=3, random_state=42).fit_predict(X)
dbscan = DBSCAN(eps=0.8, min_samples=5).fit_predict(X)          # -1 marks noise
agglomerative = AgglomerativeClustering(n_clusters=3).fit_predict(X)
coords = PCA(n_components=2, random_state=42).fit_transform(X)  # for plotting
```

## Metrics

- **Classification**: accuracy, F1 (balances precision and recall), ROC-AUC (ranking quality across all thresholds). SVC scores come from its decision function.
- **Regression**: RMSE (error in target units), MAE (robust average error), R² (variance explained; 0 means no better than predicting the mean).
- **Clustering**: silhouette (cohesion vs separation, −1 to 1), adjusted Rand index (agreement with known iris species, corrected for chance), cluster and noise counts.
- **Cross-validation**: each metric becomes the mean over folds plus a `*_std` column showing fold-to-fold spread.

## Project layout

```
ml_zoo/
  zoo/
    algorithms.py   # registry: name -> description + estimator factory
    data.py         # breast_cancer / diabetes / iris loaders and splits
    run.py          # evaluation modes, metrics, tables, orchestration
    plots.py        # confusion grid, ROC, regression, importance, clusters
    report.py       # Markdown report generation
    __main__.py     # python -m zoo entry point
  tests/test_zoo.py
  output/           # report.md, results.json, plots (gitignored)
```

To add an algorithm, append one entry to `CLASSIFIERS`, `REGRESSORS`, or `CLUSTERERS` in `zoo/algorithms.py`; the runner, tables, JSON, report, and plots pick it up automatically. Classification plots assume a binary target.

For a production-style project with tuning, artifact export, batch prediction, and a serving API, see the `mlpipeline/` project in the repository root.
