from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.datos import SEMILLA
from src.modelos import ESPACIOS


def crear_busquedas(pipeline, ensamble, folds):
    opciones = dict(
        cv=folds,
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
        refit="f1_macro",
        n_jobs=1,
        return_train_score=True,
        error_score="raise",
    )
    espacio = ESPACIOS[ensamble]
    return {
        "grid": GridSearchCV(clone(pipeline), espacio, **opciones),
        "random": RandomizedSearchCV(
            clone(pipeline), espacio, n_iter=6, random_state=SEMILLA, **opciones
        ),
    }
