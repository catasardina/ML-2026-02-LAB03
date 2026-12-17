"""Interfaz web Laboratorio 03.

    streamlit run app.py
"""

import json
import os
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.analisis import NOMBRE_BASE, NOMBRE_BUS, NOMBRE_EMB, NOMBRE_ENS
from src.datos import N_FOLDS
from src.evaluacion import ESTRATEGIAS, datos_test
from src.modelos import EMBEDDINGS, ESPACIOS

RAIZ = Path(__file__).parent
RESULTADOS = Path(os.environ.get("LAB03_RESULTADOS", RAIZ / "resultados" / "piloto"))
CACHE = Path(os.environ.get("LAB03_CACHE", RAIZ / "data" / "cache"))
AZUL, ROJO, VERDE, GRIS = "#257de0", "#ec4647", "#008a17", "#c8c8c8"

st.set_page_config(page_title="LAB 03 · Reconocimiento facial con ensambles", layout="wide")


@st.cache_data
def test_de(base: str) -> dict:
    return datos_test(base, RESULTADOS, CACHE)


@st.cache_resource
def modelo_de(base: str, emb: str, ens: str, bus: str):
    return joblib.load(RESULTADOS / base / f"{emb}_{ens}" / f"{bus}.joblib")


@st.cache_data
def registro_de(base: str, emb: str, ens: str, bus: str) -> dict:
    resumen = pd.read_csv(RESULTADOS / base / f"{emb}_{ens}" / "resumen_cv.csv")
    fila = resumen.set_index("busqueda").loc[bus].to_dict()
    fila["mejores_parametros"] = json.loads(fila["mejores_parametros"])
    return fila


@st.cache_data
def predicciones_de(base: str, emb: str, ens: str, bus: str) -> tuple[np.ndarray, np.ndarray]:
    datos = test_de(base)
    modelo = modelo_de(base, emb, ens, bus)
    return modelo.predict(datos["X"]), modelo.predict_proba(datos["X"])


def imagen(vector: np.ndarray, forma: tuple[int, int], alto: int = 320) -> Image.Image:
    pixeles = vector.reshape(forma)
    pixeles = (pixeles - pixeles.min()) / max(float(np.ptp(pixeles)), 1e-9)
    foto = Image.fromarray((255 * pixeles).astype(np.uint8))
    return foto.resize((round(alto * forma[1] / forma[0]), alto), Image.BICUBIC)


def disponible(base: str, emb: str, ens: str, bus: str) -> bool:
    carpeta = RESULTADOS / base / f"{emb}_{ens}"
    return (carpeta / f"{bus}.joblib").exists() and (carpeta / "resumen_cv.csv").exists()


# ---------------------------------------------------------------- selección
bases = [b for b in NOMBRE_BASE if any((RESULTADOS / b).glob("*/resumen_cv.csv"))]
st.title("Reconocimiento facial con ensambles")
st.caption("Embedding (PCA, LDA o Fisherfaces) + ensamble (Random Forest, AdaBoost o "
           "Gradient Boosting) entrenados con el 75 % de cada base; se prueba con el 25 % TEST.")
if not bases:
    st.error("No hay modelos entrenados. Ejecute primero `python main.py --modo todo`.")
    st.stop()

with st.sidebar:
    st.header("Modelo")
    base = st.radio("Base", bases, format_func=NOMBRE_BASE.get, horizontal=True)
    emb = st.selectbox("Embedding", EMBEDDINGS, format_func=NOMBRE_EMB.get)
    ens = st.selectbox("Ensamble", tuple(ESPACIOS), format_func=NOMBRE_ENS.get)
    bus = st.radio("Búsqueda de hiperparámetros", ESTRATEGIAS, format_func=NOMBRE_BUS.get)

    if not disponible(base, emb, ens, bus):
        st.error("Este pipeline aún no está entrenado.")
        st.stop()

    reg = registro_de(base, emb, ens, bus)
    st.divider()
    st.subheader("Selección (CV sobre TRAIN)")
    st.metric("macro-F1 CV", f"{reg['f1_cv']:.3f}", help=f"± {reg['de_f1_cv']:.3f} entre 3 folds")
    st.caption(f"{reg['candidatos']} candidatos · {reg['candidatos'] * N_FOLDS} ajustes · "
               f"{reg['segundos_busqueda']:.1f} s de búsqueda")
    st.json({k.removeprefix("clasificador__"): v
             for k, v in reg["mejores_parametros"].items()}, expanded=True)

datos = test_de(base)
X, y, nombres, forma = datos["X"], datos["y"], datos["nombres"], datos["forma_imagen"]
pred, proba = predicciones_de(base, emb, ens, bus)
aciertos = pred == y

c1, c2, c3 = st.columns(3)
c1.metric("Accuracy TEST", f"{aciertos.mean():.3f}")
c2.metric("Errores en TEST", f"{int((~aciertos).sum())} de {len(y)}")
c3.metric("Identidades", len(nombres))

# ------------------------------------------------------------- foto de TEST
filtro = st.segmented_control(
    "Fotografías de TEST", ["Todas", "Aciertos", "Errores"], default="Todas"
) or "Todas"
mascara = {"Todas": np.ones_like(aciertos), "Aciertos": aciertos, "Errores": ~aciertos}[filtro]
candidatas = np.flatnonzero(mascara)
if len(candidatas) == 0:
    st.info(f"No hay fotografías en «{filtro}» para este modelo.")
    st.stop()

clave = f"foto_{base}"
if clave not in st.session_state or st.session_state[clave] not in candidatas:
    st.session_state[clave] = int(candidatas[0])

col_sel, col_azar = st.columns([4, 1])
with col_azar:
    st.write("")
    if st.button("Foto al azar", width="stretch"):
        st.session_state[clave] = int(np.random.default_rng().choice(candidatas))
with col_sel:
    st.selectbox(
        "Foto", candidatas, key=clave,
        format_func=lambda i: f"TEST #{i} · {nombres[y[i]]} (ID {y[i]})",
    )
i = st.session_state[clave]

# ---------------------------------------------------------------- resultado
izq, der = st.columns([1, 2], gap="large")
with izq:
    st.image(imagen(X[i], forma), caption=f"Foto TEST #{i}")
    st.markdown(f"**Identidad real:** {nombres[y[i]]} · ID {y[i]}")

with der:
    correcto = pred[i] == y[i]
    if correcto:
        st.success(f"Acierto · ID predicho {pred[i]} · {nombres[pred[i]]}", icon="Acierto")
    else:
        st.error(f"Error · ID predicho {pred[i]} · {nombres[pred[i]]}", icon ="Error")
    st.caption(f"Probabilidad de la clase predicha: {proba[i, pred[i]]:.3f} · "
               f"de la clase real: {proba[i, y[i]]:.3f}")

    tabla = pd.DataFrame({
        "ID": np.arange(len(nombres)),
        "Identidad": nombres,
        "Probabilidad": proba[i],
    })
    tabla["Clase"] = np.where(tabla.ID == y[i], "Real",
                              np.where(tabla.ID == pred[i], "Predicha", "Otra"))
    tabla["Etiqueta"] = tabla.ID.astype(str) + " · " + tabla.Identidad
    top = tabla.nlargest(10, "Probabilidad")
    if y[i] not in top.ID.values:
        top = pd.concat([top, tabla[tabla.ID == y[i]]])
    color_real = VERDE if correcto else AZUL
    grafico = alt.Chart(top).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Etiqueta:N", sort="-x", title=None,
              axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        color=alt.Color("Clase:N", scale=alt.Scale(
            domain=["Real", "Predicha", "Otra"], range=[color_real, ROJO, GRIS])),
        tooltip=["ID", "Identidad", alt.Tooltip("Probabilidad:Q", format=".3f")],
    ).properties(title="Probabilidades por clase (10 mayores)", height=26 * len(top))
    st.altair_chart(grafico, width="stretch")

    if not correcto:
        otras = np.flatnonzero(y == pred[i])
        if len(otras):
            st.image(imagen(X[otras[0]], forma, 140), width=140 * forma[1] // forma[0] + 1,
                     caption=f"Otra foto TEST de la identidad predicha ({nombres[pred[i]]})")

with st.expander("Probabilidades de todas las clases"):
    st.dataframe(tabla.drop(columns="Etiqueta").sort_values("Probabilidad", ascending=False),
                 hide_index=True, width="stretch")

st.caption("El pipeline se carga desde disco y solo se usa `predict` / `predict_proba`: "
           "la foto recorre T.transform y f.predict sin reajustar ninguno de los dos.")
