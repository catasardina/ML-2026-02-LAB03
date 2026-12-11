import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.busquedas import crear_busquedas
from src.datos import BASES, SEMILLA, cargar_base, crear_folds, separar_train_test
from src.modelos import EMBEDDINGS, ESPACIOS, crear_pipeline


def ejecutar_piloto(args: argparse.Namespace) -> None:
    base = cargar_base(args.base, args.cache)
    train, test = separar_train_test(base.y)
    X_train, y_train = base.X[train], base.y[train]
    folds = crear_folds(X_train, y_train)
    pipeline = crear_pipeline(args.embedding, args.ensamble, len(base.nombres))

    salida = args.salida / args.base / f"{args.embedding}_{args.ensamble}"
    salida.mkdir(parents=True, exist_ok=True)
    indices = {"train": train, "test": test}
    for numero, (subtrain, validacion) in enumerate(folds, start=1):
        indices[f"fold_{numero}_subtrain"] = train[subtrain]
        indices[f"fold_{numero}_validacion"] = train[validacion]
    np.savez(salida / "indices.npz", **indices)

    metadatos = {
        "base": args.base,
        "semilla": SEMILLA,
        "fotos": len(base.y),
        "train": len(train),
        "test": len(test),
        "clases": len(base.nombres),
        "forma_imagen": base.forma_imagen,
        "nombres_por_id": base.nombres,
        "fotos_por_id": np.bincount(base.y).tolist(),
        "equipo": {
            "sistema": platform.platform(),
            "procesador": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
            "cpu_logicas": os.cpu_count(),
            "hilos_por_ajuste": 1,
        },
        "python": platform.python_version(),
        "librerias": {
            paquete: version(paquete)
            for paquete in (
                "scikit-learn", "numpy", "scipy", "pandas", "joblib", "Pillow", "threadpoolctl"
            )
        },
    }
    (salida / "metadatos.json").write_text(
        json.dumps(metadatos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{args.base}: {len(train)} fotos TRAIN, {len(test)} TEST reservadas")

    resumen = []
    for estrategia, busqueda in crear_busquedas(pipeline, args.ensamble, folds).items():
        print(f"Ejecutando {estrategia} con {args.embedding} y {args.ensamble}...", flush=True)
        with threadpool_limits(limits=1):
            inicio = perf_counter()
            busqueda.fit(X_train, y_train)
            segundos = perf_counter() - inicio

        candidatos = pd.DataFrame(busqueda.cv_results_)
        candidatos.to_csv(salida / f"{estrategia}_cv.csv", index=False)
        joblib.dump(busqueda.best_estimator_, salida / f"{estrategia}.joblib", compress=3)
        ganador = candidatos.iloc[busqueda.best_index_]
        resumen.append({
            "base": args.base,
            "embedding": args.embedding,
            "ensamble": args.ensamble,
            "busqueda": estrategia,
            "candidatos": len(candidatos),
            "f1_cv": busqueda.best_score_,
            "de_f1_cv": ganador["std_test_f1_macro"],
            "accuracy_cv": ganador["mean_test_accuracy"],
            "segundos_busqueda": segundos,
            "mejores_parametros": json.dumps(busqueda.best_params_, sort_keys=True),
        })
        print(f"  Macro-F1 CV = {busqueda.best_score_:.4f} ({segundos:.1f} s)")

    pd.DataFrame(resumen).to_csv(salida / "resumen_cv.csv", index=False)
    print(f"Resultados en {salida}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta el piloto de validación cruzada del Laboratorio 03."
    )
    parser.add_argument("--base", choices=BASES, default="olivetti")
    parser.add_argument("--embedding", choices=EMBEDDINGS, default="pca")
    parser.add_argument("--ensamble", choices=ESPACIOS, default="rf")
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--salida", type=Path, default=Path("resultados/piloto"))
    ejecutar_piloto(parser.parse_args())


if __name__ == "__main__":
    main()
