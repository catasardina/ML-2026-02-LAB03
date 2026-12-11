from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.datos import SEMILLA


EMBEDDINGS = ("pca", "lda", "fisherfaces")
ESPACIOS = {
    "rf": {
        "clasificador__n_estimators": [100, 200],
        "clasificador__max_depth": [10, 20, None],
        "clasificador__min_samples_leaf": [1, 2],
    },
    "ada": {
        "clasificador__n_estimators": [100, 200],
        "clasificador__learning_rate": [0.05, 0.1, 1.0],
        "clasificador__estimator__max_depth": [1, 2],
    },
    "gb": {
        "clasificador__n_estimators": [50, 100],
        "clasificador__learning_rate": [0.05, 0.1],
        "clasificador__max_depth": [1, 2, 3],
    },
}


def crear_pipeline(embedding: str, ensamble: str, n_clases: int) -> Pipeline:
    dimension_lda = min(20, n_clases - 1)
    representaciones = {
        "pca": PCA(n_components=20, svd_solver="full"),
        "lda": LinearDiscriminantAnalysis(n_components=dimension_lda, solver="svd"),
        "fisherfaces": Pipeline([
            ("pca", PCA(n_components=100, svd_solver="full")),
            ("lda", LinearDiscriminantAnalysis(n_components=dimension_lda, solver="svd")),
        ]),
    }
    clasificadores = {
        "rf": RandomForestClassifier(
            bootstrap=True, max_features="sqrt", n_jobs=1, random_state=SEMILLA
        ),
        "ada": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(random_state=SEMILLA), random_state=SEMILLA
        ),
        "gb": GradientBoostingClassifier(
            loss="log_loss", subsample=1.0, random_state=SEMILLA
        ),
    }
    return Pipeline([
        ("embedding", representaciones[embedding]),
        ("clasificador", clasificadores[ensamble]),
    ])
