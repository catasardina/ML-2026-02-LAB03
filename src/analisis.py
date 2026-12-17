"""Tablas y figuras para comparar ensambles y estrategias de búsqueda.

Las decisiones (qué ensamble "gana") se toman con macro-F1 de validación
cruzada; TEST solo se informa como estimación final.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluacion import unir_resumenes  # noqa: E402
from src.modelos import EMBEDDINGS, ESPACIOS  # noqa: E402

NOMBRE_EMB = {"pca": "PCA", "lda": "LDA", "fisherfaces": "Fisherfaces"}
NOMBRE_ENS = {"rf": "Random Forest", "ada": "AdaBoost", "gb": "Gradient Boosting"}
NOMBRE_BUS = {"grid": "GridSearchCV", "random": "RandomizedSearchCV"}
NOMBRE_BASE = {"olivetti": "Olivetti", "lfw": "LFW"}
COLOR = {"grid": "#257de0", "random": "#f47230"}
TINTA = "#191919"
TINTA_2 = "#666666"
REJILLA = "#e6e6e6"

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": REJILLA,
    "axes.labelcolor": TINTA_2,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlecolor": TINTA,
    "xtick.color": TINTA_2,
    "ytick.color": TINTA_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": REJILLA,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "figure.dpi": 150,
})


def tabla_grid_vs_random(resumen: pd.DataFrame) -> pd.DataFrame:
    claves = ["base", "embedding", "ensamble"]
    g = resumen[resumen.busqueda == "grid"].set_index(claves)
    r = resumen[resumen.busqueda == "random"].set_index(claves)
    tabla = pd.DataFrame({
        "f1_cv_grid": g.f1_cv,
        "f1_cv_random": r.f1_cv,
        "ganancia_f1_cv_grid": g.f1_cv - r.f1_cv,
        "f1_test_grid": g.f1_test,
        "f1_test_random": r.f1_test,
        "ganancia_f1_test_grid": g.f1_test - r.f1_test,
        "segundos_grid": g.segundos_busqueda,
        "segundos_random": r.segundos_busqueda,
        "segundos_ahorrados": g.segundos_busqueda - r.segundos_busqueda,
        "ahorro_tiempo_pct": 100 * (1 - r.segundos_busqueda / g.segundos_busqueda),
        "mismos_parametros": g.mejores_parametros == r.mejores_parametros,
        # Grid evalúa un superconjunto de candidatos con los mismos folds.
        "grid_ge_random_cv": g.f1_cv >= r.f1_cv - 1e-12,
    }).reset_index()
    return tabla


def mejores_ensambles(resumen: pd.DataFrame) -> pd.DataFrame:
    """Ensamble ganador por base y representación, elegido por macro-F1 CV de Grid."""
    grid = resumen[resumen.busqueda == "grid"]
    idx = grid.groupby(["base", "embedding"])["f1_cv"].idxmax()
    cols = ["base", "embedding", "ensamble", "f1_cv", "de_f1_cv", "f1_test",
            "accuracy_test", "segundos_busqueda", "mejores_parametros"]
    return grid.loc[idx, cols].reset_index(drop=True)


def _orden(resumen: pd.DataFrame) -> pd.DataFrame:
    r = resumen.copy()
    r["_e"] = r.embedding.map({e: i for i, e in enumerate(EMBEDDINGS)})
    r["_c"] = r.ensamble.map({e: i for i, e in enumerate(ESPACIOS)})
    return r.sort_values(["_e", "_c"])


def _barras(ax, datos: pd.DataFrame, columna: str, error: str | None = None,
            log: bool = False) -> None:
    datos = _orden(datos)
    combos = datos[datos.busqueda == "grid"][["embedding", "ensamble"]].values.tolist()
    x = np.arange(len(combos))
    ancho = 0.38
    for desplazamiento, estrategia in ((-ancho / 2, "grid"), (ancho / 2, "random")):
        d = datos[datos.busqueda == estrategia].set_index(["embedding", "ensamble"])
        valores = [d.loc[tuple(c), columna] for c in combos]
        errores = [d.loc[tuple(c), error] for c in combos] if error else None
        ax.bar(x + desplazamiento, valores, ancho - 0.04, color=COLOR[estrategia],
               label=NOMBRE_BUS[estrategia], yerr=errores,
               error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": TINTA_2})
    ax.set_xticks(x, [f"{NOMBRE_ENS[c[1]].replace(' ', chr(10))}" for c in combos],
                  fontsize=7)
    # Etiqueta del embedding bajo cada grupo de tres ensambles.
    for i, emb in enumerate(EMBEDDINGS):
        ax.text(3 * i + 1, -0.2, NOMBRE_EMB[emb], transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color=TINTA, fontweight="bold")
        if i:
            ax.axvline(3 * i - 0.5, color=REJILLA, linewidth=0.8)
    if log:
        ax.set_yscale("log")


def figura_calidad(resumen: pd.DataFrame, destino: Path) -> None:
    bases = [b for b in NOMBRE_BASE if b in set(resumen.base)]
    fig, ejes = plt.subplots(len(bases), 2, figsize=(11, 3.6 * len(bases)), squeeze=False)
    for fila, base in enumerate(bases):
        d = resumen[resumen.base == base]
        _barras(ejes[fila, 0], d, "f1_cv", "de_f1_cv")
        ejes[fila, 0].set_title(f"{NOMBRE_BASE[base]} · macro-F1 CV (media ± DE, 3 folds)")
        _barras(ejes[fila, 1], d, "f1_test")
        ejes[fila, 1].set_title(f"{NOMBRE_BASE[base]} · macro-F1 TEST (25 %)")
        for ax in ejes[fila]:
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("macro-F1")
    ejes[0, 1].legend(loc="upper right", fontsize=8)
    fig.tight_layout(h_pad=3)
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)


def figura_tiempo(resumen: pd.DataFrame, destino: Path) -> None:
    bases = [b for b in NOMBRE_BASE if b in set(resumen.base)]
    fig, ejes = plt.subplots(1, len(bases), figsize=(7 * len(bases), 3.6), squeeze=False)
    for col, base in enumerate(bases):
        ax = ejes[0, col]
        _barras(ax, resumen[resumen.base == base], "segundos_busqueda", log=True)
        ax.set_title(f"{NOMBRE_BASE[base]} · tiempo total de búsqueda")
        ax.set_ylabel("segundos (escala log)")
    ejes[0, 0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)


def figura_costo_calidad(resumen: pd.DataFrame, destino: Path) -> None:
    bases = [b for b in NOMBRE_BASE if b in set(resumen.base)]
    fig, ejes = plt.subplots(1, len(bases), figsize=(5.5 * len(bases), 4), squeeze=False)
    abrev = {"rf": "RF", "ada": "ADA", "gb": "GB"}
    for col, base in enumerate(bases):
        ax = ejes[0, col]
        ax.grid(True, axis="both")
        d = resumen[resumen.base == base]
        for estrategia in ("grid", "random"):
            e = d[d.busqueda == estrategia]
            ax.scatter(e.segundos_busqueda, e.f1_test, s=36, color=COLOR[estrategia],
                       edgecolor="white", linewidth=1.2, label=NOMBRE_BUS[estrategia], zorder=3)
        # Une cada par Grid/Random de la misma combinación.
        for (emb, ens), par in d.groupby(["embedding", "ensamble"]):
            par = par.set_index("busqueda")
            if {"grid", "random"} <= set(par.index):
                ax.plot(par.loc[["random", "grid"], "segundos_busqueda"],
                        par.loc[["random", "grid"], "f1_test"], color=REJILLA, zorder=2)
                ax.annotate(f"{NOMBRE_EMB[emb]}+{abrev[ens]}",
                            (par.loc["grid", "segundos_busqueda"], par.loc["grid", "f1_test"]),
                            xytext=(4, 2), textcoords="offset points", fontsize=6,
                            color=TINTA_2)
        ax.set_xscale("log")
        ax.set_xlabel("tiempo de búsqueda (s, escala log)")
        ax.set_ylabel("macro-F1 TEST")
        ax.set_title(f"{NOMBRE_BASE[base]} · costo frente a calidad")
    ejes[0, 0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)


def figura_confusion(salida: Path, fila: pd.Series, destino: Path) -> None:
    carpeta = salida / fila.base / f"{fila.embedding}_{fila.ensamble}"
    matriz = pd.read_csv(carpeta / f"{fila.busqueda}_confusion.csv", index_col=0)
    n = len(matriz)
    lado = max(5, min(12, 0.17 * n + 2))
    fig, ax = plt.subplots(figsize=(lado, lado))
    ax.grid(False)
    # Normalizada por fila: en LFW las identidades tienen tamaños muy distintos y
    # los conteos absolutos ocultarían los errores de las identidades pequeñas.
    filas = matriz.values.sum(axis=1, keepdims=True)
    proporcion = np.divide(matriz.values, filas, out=np.zeros(matriz.shape), where=filas > 0)
    imagen = ax.imshow(proporcion, cmap="Blues", vmin=0, vmax=1)
    ticks = np.arange(n)
    ax.set_xticks(ticks, ticks, fontsize=5, rotation=90)
    ax.set_yticks(ticks, ticks, fontsize=5)
    ax.set_xlabel("ID predicho")
    ax.set_ylabel("ID real")
    ax.set_title(
        f"{NOMBRE_BASE[fila.base]} · {NOMBRE_EMB[fila.embedding]} + {NOMBRE_ENS[fila.ensamble]}"
        f" ({NOMBRE_BUS[fila.busqueda]})\nmacro-F1 TEST = {fila.f1_test:.3f}"
    )
    fig.colorbar(imagen, ax=ax, fraction=0.046, pad=0.04, label="proporción de las fotos TEST de la identidad real")
    fig.tight_layout()
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)


def _md(df: pd.DataFrame, decimales: int = 3) -> str:
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "sí" if v else "no"
        if isinstance(v, (float, np.floating)):
            return f"{v:.{decimales}f}"
        return str(v)
    cabecera = "| " + " | ".join(df.columns) + " |"
    separador = "|" + "---|" * len(df.columns)
    filas = ["| " + " | ".join(fmt(v) for v in fila) + " |" for fila in df.itertuples(index=False)]
    return "\n".join([cabecera, separador, *filas])


def informe_markdown(resumen: pd.DataFrame, comparacion: pd.DataFrame,
                     mejores: pd.DataFrame) -> str:
    partes = ["# Resumen de resultados · Laboratorio 03", ""]
    partes += [
        "Selección por macro-F1 de validación cruzada (3 folds sobre TRAIN). "
        "TEST (25 %) solo se informa; no se usó para elegir.", "",
    ]

    partes += ["## 1. ¿Qué ensamble reconoce mejor en cada base y representación?", ""]
    tabla = mejores.assign(
        embedding=mejores.embedding.map(NOMBRE_EMB), ensamble=mejores.ensamble.map(NOMBRE_ENS)
    )[["base", "embedding", "ensamble", "f1_cv", "de_f1_cv", "f1_test", "accuracy_test"]]
    partes += [_md(tabla), ""]
    for base, d in resumen[resumen.busqueda == "grid"].groupby("base"):
        mejor = d.loc[d.f1_cv.idxmax()]
        partes.append(
            f"- **{NOMBRE_BASE.get(base, base)}**: mejor configuración global por CV = "
            f"{NOMBRE_EMB[mejor.embedding]} + {NOMBRE_ENS[mejor.ensamble]} "
            f"(macro-F1 CV {mejor.f1_cv:.3f} ± {mejor.de_f1_cv:.3f}; TEST {mejor.f1_test:.3f})."
        )
    partes.append("")

    partes += ["## 2. ¿Cuánto macro-F1 se gana al explorar los 12 candidatos?", ""]
    c = comparacion.assign(
        embedding=comparacion.embedding.map(NOMBRE_EMB),
        ensamble=comparacion.ensamble.map(NOMBRE_ENS),
    )
    partes += [_md(c[["base", "embedding", "ensamble", "f1_cv_grid", "f1_cv_random",
                      "ganancia_f1_cv_grid", "f1_test_grid", "f1_test_random",
                      "ganancia_f1_test_grid", "mismos_parametros"]]), ""]
    for base, d in comparacion.groupby("base"):
        partes.append(
            f"- **{NOMBRE_BASE.get(base, base)}**: ganancia media de Grid en CV = "
            f"{d.ganancia_f1_cv_grid.mean():+.4f} (máx. {d.ganancia_f1_cv_grid.max():+.4f}); "
            f"en TEST = {d.ganancia_f1_test_grid.mean():+.4f}. Mismo ganador en "
            f"{int(d.mismos_parametros.sum())} de {len(d)} combinaciones."
        )
    fallas = comparacion[~comparacion.grid_ge_random_cv]
    partes.append(
        "- Comprobación: el mejor CV de Grid iguala o supera al de Random en todas las "
        "combinaciones." if fallas.empty else
        f"- ATENCIÓN: Grid queda bajo Random en {len(fallas)} combinaciones; revisar folds."
    )
    partes.append("")

    partes += ["## 3. ¿Qué tiempo ahorra RandomizedSearch al explorar solo 6?", ""]
    partes += [_md(c[["base", "embedding", "ensamble", "segundos_grid", "segundos_random",
                      "segundos_ahorrados", "ahorro_tiempo_pct"]], 1), ""]
    for base, d in comparacion.groupby("base"):
        tg, tr = d.segundos_grid.sum(), d.segundos_random.sum()
        partes.append(
            f"- **{NOMBRE_BASE.get(base, base)}**: Grid {tg:.1f} s, Random {tr:.1f} s en total; "
            f"ahorro {tg - tr:.1f} s ({100 * (1 - tr / tg):.1f} %)."
        )
    partes.append("")

    partes += ["## 4. Datos para la recomendación", ""]
    for base, d in comparacion.groupby("base"):
        perdida = d.ganancia_f1_cv_grid
        partes.append(
            f"- **{NOMBRE_BASE.get(base, base)}**: Random pierde en promedio "
            f"{perdida.mean():.4f} de macro-F1 CV y ahorra "
            f"{d.ahorro_tiempo_pct.mean():.1f} % del tiempo. Pérdida > 0,01 en "
            f"{int((perdida > 0.01).sum())} de {len(d)} combinaciones."
        )
    partes += ["", "Figuras: `calidad.png`, `tiempo.png`, `costo_vs_calidad.png`, "
               "`confusion_<base>.png`.", ""]
    return "\n".join(partes)


def analizar(salida: Path) -> Path | None:
    resumen = unir_resumenes(salida)
    if resumen is None:
        return None
    destino = salida / "analisis"
    destino.mkdir(parents=True, exist_ok=True)

    comparacion = tabla_grid_vs_random(resumen)
    comparacion.to_csv(destino / "grid_vs_random.csv", index=False)
    mejores = mejores_ensambles(resumen)
    mejores.to_csv(destino / "mejor_ensamble_por_representacion.csv", index=False)

    figura_calidad(resumen, destino / "calidad.png")
    figura_tiempo(resumen, destino / "tiempo.png")
    figura_costo_calidad(resumen, destino / "costo_vs_calidad.png")
    for base, d in resumen.groupby("base"):
        grid = d[d.busqueda == "grid"]
        figura_confusion(salida, grid.loc[grid.f1_cv.idxmax()], destino / f"confusion_{base}.png")

    (destino / "resumen.md").write_text(
        informe_markdown(resumen, comparacion, mejores), encoding="utf-8"
    )
    print(f"Análisis en {destino}")
    return destino
