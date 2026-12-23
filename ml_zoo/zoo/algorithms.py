from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, HuberRegressor, LinearRegression, LogisticRegression, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


@dataclass(frozen=True)
class Algorithm:
    description: str
    build: Callable[[int], Any]


CLASSIFIERS: dict[str, Algorithm] = {
    "logistic_regression": Algorithm(
        "Linear decision boundary; outputs probabilities",
        lambda seed: LogisticRegression(max_iter=5000),
    ),
    "linear_discriminant_analysis": Algorithm(
        "Projects onto class-separating directions assuming shared covariance",
        lambda seed: LinearDiscriminantAnalysis(),
    ),
    "k_nearest_neighbors": Algorithm(
        "Majority vote among the 5 closest training points",
        lambda seed: KNeighborsClassifier(n_neighbors=5),
    ),
    "gaussian_naive_bayes": Algorithm(
        "Per-class Gaussian likelihoods; assumes independent features",
        lambda seed: GaussianNB(),
    ),
    "decision_tree": Algorithm(
        "Greedy axis-aligned splits, depth-limited to 4 levels",
        lambda seed: DecisionTreeClassifier(max_depth=4, random_state=seed),
    ),
    "random_forest": Algorithm(
        "Bagged trees with random feature subsets",
        lambda seed: RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
    ),
    "extra_trees": Algorithm(
        "Like a random forest, but splits are chosen randomly for extra variance reduction",
        lambda seed: ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
    ),
    "adaboost": Algorithm(
        "Reweights misclassified sPamples while adding weak trees",
        lambda seed: AdaBoostClassifier(random_state=seed),
    ),
    "gradient_boosting": Algorithm(
        "Shallow trees fitted sequentially to residual errors",
        lambda seed: GradientBoostingClassifier(random_state=seed),
    ),
    "support_vector_machine": Algorithm(
        "Maximum-margin boundary with an RBF kernel",
        lambda seed: SVC(kernel="rbf", random_state=seed),
    ),
    "neural_network_mlp": Algorithm(
        "One hidden layer of 64 ReLU units, trained by backpropagation",
        lambda seed: MLPClassifier(hidden_layer_sizes=(64,), max_iter=2000, random_state=seed),
    ),
}

REGRESSORS: dict[str, Algorithm] = {
    "linear_regression": Algorithm(
        "Least-squares fit of a linear function",
        lambda seed: LinearRegression(),
    ),
    "ridge": Algorithm(
        "Linear regression with L2 regularization",
        lambda seed: Ridge(alpha=1.0),
    ),
    "elastic_net": Algorithm(
        "Linear regression with combined L1 and L2 regularization",
        lambda seed: ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000),
    ),
    "huber": Algorithm(
        "Linear regression that down-weights large residuals",
        lambda seed: HuberRegressor(max_iter=1000),
    ),
    "k_nearest_neighbors": Algorithm(
        "Average of the 5 closest training targets",
        lambda seed: KNeighborsRegressor(n_neighbors=5),
    ),
    "decision_tree": Algorithm(
        "Piecewise-constant regression tree, depth-limited to 4 levels",
        lambda seed: DecisionTreeRegressor(max_depth=4, random_state=seed),
    ),
    "random_forest": Algorithm(
        "Average of many randomized regression trees",
        lambda seed: RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1),
    ),
    "gradient_boosting": Algorithm(
        "Sequentially boosted regression trees",
        lambda seed: GradientBoostingRegressor(random_state=seed),
    ),
    "support_vector_machine": Algorithm(
        "Kernel regression inside an epsilon-insensitive tube",
        lambda seed: SVR(kernel="rbf"),
    ),
    "neural_network_mlp": Algorithm(
        "One hidden layer of 64 ReLU units, trained by backpropagation",
        lambda seed: MLPRegressor(
            hidden_layer_sizes=(64,), max_iter=3000, early_stopping=True, random_state=seed
        ),
    ),
}

CLUSTERERS: dict[str, Algorithm] = {
    "k_means": Algorithm(
        "Partition into 3 clusters around iteratively refined centroids",
        lambda seed: KMeans(n_clusters=3, n_init=10, random_state=seed),
    ),
    "gaussian_mixture": Algorithm(
        "Soft clusters from 3 fitted Gaussian distributions",
        lambda seed: GaussianMixture(n_components=3, random_state=seed),
    ),
    "dbscan": Algorithm(
        "Density-based clusters with explicit noise labels",
        lambda seed: DBSCAN(eps=0.8, min_samples=5),
    ),
    "agglomerative": Algorithm(
        "Bottom-up merging of the closest clusters",
        lambda seed: AgglomerativeClustering(n_clusters=3),
    ),
}

PCA_COMPONENTS = 2
