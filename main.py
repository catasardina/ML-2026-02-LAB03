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

TODAS = "todas"
MODOS = ("piloto", "busquedas", "evaluar", "analizar", "todo")


def bases_de(args: argparse.Namespace) -> tuple[str, ...]:
    return BASES if args.base == TODAS else (args.base,)

def busqueda_terminada(carpeta: Path) -> bool:
    # resumen_cv.csv es lo último que escribe ejecutar_piloto.
    return (carpeta / "resumen_cv.csv").exists() and all(
        (carpeta / f"{estrategia}.joblib").exists() for estrategia in ("grid", "random")
    )
def ejecutar_busquedas(args: argparse.Namespace) -> None:
    """Repite el piloto para las 9 combinaciones de cada base (18 búsquedas por base)."""
    for base in bases_de(args):
        for embedding in EMBEDDINGS:
            for ensamble in ESPACIOS:
                carpeta = args.salida / base / f"{embedding}_{ensamble}"
                if busqueda_terminada(carpeta) and not args.forzar:
                    print(f"{base} {embedding}+{ensamble}: ya terminada, se omite")
                    continue
                combinacion = argparse.Namespace(
                    **{**vars(args), "base": base, "embedding": embedding, "ensamble": ensamble}
                )
                ejecutar_piloto(combinacion)

def ejecutar_evaluacion(args: argparse.Namespace) -> None:
    from src.evaluacion import evaluar_base, pendientes, unir_resumenes

    for base in bases_de(args):
        faltan = pendientes(args.salida, base)
        if faltan:
            # TEST solo se consulta cuando terminan las 18 búsquedas de la base.
            print(f"{base}: faltan {len(faltan)} de 9 combinaciones ({', '.join(faltan)}); "
                  "no se evalúa en TEST todavía")
            continue
        evaluar_base(base, args.salida, args.cache)
    unir_resumenes(args.salida)

def ejecutar_analisis(args: argparse.Namespace) -> None:
    from src.analisis import analizar

    analizar(args.salida)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta el piloto de validación cruzada del Laboratorio 03."
    )
    parser.add_argument("--base", choices=(*BASES, TODAS), default="olivetti")
    parser.add_argument("--embedding", choices=EMBEDDINGS, default="pca")
    parser.add_argument("--ensamble", choices=ESPACIOS, default="rf")
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--salida", type=Path, default=Path("resultados/piloto"))
    parser.add_argument(
        "--modo", choices=MODOS, default="piloto",
        help="piloto: una combinación (por defecto); busquedas: las 9 combinaciones de "
             "--base; evaluar: TEST de las bases terminadas; analizar: tablas y figuras; "
             "todo: busquedas + evaluar + analizar",
    )
    parser.add_argument("--forzar", action="store_true",
                        help="repetir búsquedas que ya terminaron")
    args = parser.parse_args()

    if args.modo == "piloto":
        if args.base == TODAS:
            parser.error("el modo piloto usa una sola base")
        ejecutar_piloto(args)
    if args.modo in ("busquedas", "todo"):
        ejecutar_busquedas(args)
    if args.modo in ("evaluar", "todo"):
        ejecutar_evaluacion(args)
    if args.modo in ("analizar", "todo"):
        ejecutar_analisis(args)


if __name__ == "__main__":
    main()
