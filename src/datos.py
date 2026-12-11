from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import fetch_lfw_people, fetch_olivetti_faces
from sklearn.model_selection import StratifiedKFold, train_test_split


SEMILLA = 42
BASES = ("olivetti", "lfw")
PROPORCION_TEST = 0.25
N_FOLDS = 3


@dataclass(frozen=True)
class Rostros:
    X: NDArray
    y: NDArray
    forma_imagen: tuple[int, int]
    nombres: tuple[str, ...]


def cargar_base(nombre: str, cache: Path) -> Rostros:
    if nombre == "olivetti":
        base = fetch_olivetti_faces(
            data_home=str(cache), shuffle=True, random_state=SEMILLA
        )
        nombres = tuple(f"Identidad {i}" for i in np.unique(base.target))
        return Rostros(base.data, base.target, base.images.shape[1:], nombres)

    if nombre == "lfw":
        base = fetch_lfw_people(data_home=str(cache), min_faces_per_person=20, resize=0.5)
        ids, conteos = np.unique(base.target, return_counts=True)
        top = ids[np.argsort(-conteos, kind="stable")[:50]]
        seleccion = np.isin(base.target, top)
        ids, y = np.unique(base.target[seleccion], return_inverse=True)
        nombres = tuple(str(base.target_names[i]) for i in ids)
        return Rostros(base.data[seleccion], y, base.images.shape[1:], nombres)

    raise ValueError(f"Base desconocida: {nombre}")


def separar_train_test(y: NDArray) -> tuple[NDArray, NDArray]:
    return train_test_split(
        np.arange(len(y)), test_size=PROPORCION_TEST, stratify=y, random_state=SEMILLA
    )


def crear_folds(X_train: NDArray, y_train: NDArray) -> list[tuple[NDArray, NDArray]]:
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEMILLA)
    return list(cv.split(X_train, y_train))
