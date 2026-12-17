"""Evaluación final en TEST (Apéndice D).

Lee lo que guarda ejecutar_piloto en cada carpeta <base>/<embedding>_<ensamble>/
(indices.npz, resumen_cv.csv y los pipelines .joblib) y aplica los ganadores a
TEST sin reajustarlos.
"""

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from threadpoolctl import threadpool_limits

from src.datos import cargar_base
from src.modelos import EMBEDDINGS, ESPACIOS

ESTRATEGIAS = ("grid", "random")


def carpeta_de(salida: Path, base: str, embedding: str, ensamble: str) -> Path:
    return salida / base / f"{embedding}_{ensamble}"


def pendientes(salida: Path, base: str) -> list[str]:
    faltan = []
    for emb in EMBEDDINGS:
        for ens in ESPACIOS:
            carpeta = carpeta_de(salida, base, emb, ens)
            if not ((carpeta / "resumen_cv.csv").exists()
                    and all((carpeta / f"{e}.joblib").exists() for e in ESTRATEGIAS)):
                faltan.append(f"{emb}+{ens}")
    return faltan


def datos_test(base: str, salida: Path, cache: Path) -> dict:
    """Fotos TEST de la base, con los índices guardados por las búsquedas.

    Comprueba que todas las combinaciones usaron el mismo split.
    """
    archivos = sorted((salida / base).glob("*/indices.npz"))
    if not archivos:
        raise FileNotFoundError(f"No hay búsquedas de {base} en {salida}")
    test = np.load(archivos[0])["test"]
    for archivo in archivos[1:]:
        if not np.array_equal(np.load(archivo)["test"], test):
            raise RuntimeError(f"{archivo.parent.name} usó un split TEST distinto")

    rostros = cargar_base(base, cache)
    return {
        "X": rostros.X[test],
        "y": rostros.y[test],
        "indices": test,
        "forma_imagen": tuple(rostros.forma_imagen),
        "nombres": list(rostros.nombres),
    }


def evaluar_base(base: str, salida: Path, cache: Path) -> pd.DataFrame:
    datos = datos_test(base, salida, cache)
    X_te, y_te, nombres = datos["X"], datos["y"], datos["nombres"]
    clases = np.arange(len(nombres))

    filas = []
    for emb in EMBEDDINGS:
        for ens in ESPACIOS:
            carpeta = carpeta_de(salida, base, emb, ens)
            resumen_cv = pd.read_csv(carpeta / "resumen_cv.csv").set_index("busqueda")
            for estrategia in ESTRATEGIAS:
                modelo = joblib.load(carpeta / f"{estrategia}.joblib")
                with threadpool_limits(limits=1):
                    inicio = perf_counter()
                    pred = modelo.predict(X_te)
                    segundos = perf_counter() - inicio

                matriz = confusion_matrix(y_te, pred, labels=clases)
                pd.DataFrame(matriz, index=nombres, columns=nombres).to_csv(
                    carpeta / f"{estrategia}_confusion.csv"
                )
                prec, rec, f1, soporte = precision_recall_fscore_support(
                    y_te, pred, labels=clases, zero_division=0
                )
                pd.DataFrame({
                    "id": clases,
                    "identidad": nombres,
                    "fotos_test": soporte,
                    "aciertos": np.diag(matriz),
                    "errores": soporte - np.diag(matriz),
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                }).to_csv(carpeta / f"{estrategia}_errores_por_identidad.csv", index=False)
                pd.DataFrame({
                    "indice_base": datos["indices"],
                    "y_real": y_te,
                    "y_predicho": pred,
                    "acierto": y_te == pred,
                }).to_csv(carpeta / f"{estrategia}_predicciones_test.csv", index=False)

                fila = {"busqueda": estrategia, **resumen_cv.loc[estrategia].to_dict()}
                fila.update({
                    "f1_test": f1_score(y_te, pred, average="macro", labels=clases,
                                        zero_division=0),
                    "accuracy_test": accuracy_score(y_te, pred),
                    "errores_test": int((pred != y_te).sum()),
                    "fotos_test": int(len(y_te)),
                    "segundos_prediccion": segundos,
                    "ms_por_foto": 1000 * segundos / len(y_te),
                })
                filas.append(fila)
                print(f"{base} {emb}+{ens} {estrategia}: macro-F1 TEST = {fila['f1_test']:.4f}")

    columnas = ["base", "embedding", "ensamble", "busqueda"]
    resumen = pd.DataFrame(filas)
    resumen = resumen[columnas + [c for c in resumen.columns if c not in columnas]]
    resumen.to_csv(salida / base / "resumen_busquedas.csv", index=False)
    print(f"Resumen de {base} en {salida / base / 'resumen_busquedas.csv'}")
    return resumen


def unir_resumenes(salida: Path) -> pd.DataFrame | None:
    partes = [pd.read_csv(p) for p in sorted(salida.glob("*/resumen_busquedas.csv"))]
    if not partes:
        print("Todavía no hay bases evaluadas en TEST.")
        return None
    resumen = pd.concat(partes, ignore_index=True)
    resumen.to_csv(salida / "resumen_busquedas.csv", index=False)
    return resumen


def parametros(texto: str) -> dict:
    return json.loads(texto)
