# Laboratorio 03 · Ensambles y validación

Piloto que compara GridSearchCV y RandomizedSearchCV en Olivetti y LFW. Selecciona modelos por macro-F1 con tres folds estratificados y reserva el 25 % de las fotos para TEST.

## Ejecutar el piloto

Ejecuta estos comandos desde la raíz con Conda instalado.

```bash
conda env create -f environment.yml
conda activate lab03-ml-2026-2
python main.py
```

El piloto usa Olivetti, PCA y Random Forest por defecto. La primera carga descarga los datos en `data/cache/`. Ejecuta `python main.py --help` para ver las opciones de base, representación y ensamble.

## Resultados

La configuración predeterminada guarda el resumen de validación cruzada, los candidatos, los pipelines, los índices y los metadatos en `resultados/piloto/olivetti/pca_rf/`.


## Ejecutar el laboratorio completo

`--modo` repite el piloto para todas las combinaciones y luego evalúa y analiza. Sin `--modo`, `python main.py` sigue ejecutando solo el piloto.

```bash
python main.py --modo todo --base todas              # 36 búsquedas, TEST y análisis
```

Por etapas:

```bash
python main.py --modo busquedas --base olivetti      # 18 búsquedas (3 embeddings × 3 ensambles × 2)
python main.py --modo busquedas --base lfw
python main.py --modo evaluar --base todas           # TEST, solo en bases con las 18 búsquedas
python main.py --modo analizar                       # tablas y figuras para el informe
```

Las combinaciones ya terminadas se omiten al volver a ejecutar, así que se puede interrumpir y retomar; `--forzar` las repite. Para acortar el tiempo total se pueden correr Olivetti y LFW en dos terminales a la vez. Como referencia, en una CPU modesta Olivetti tarda unos 15 minutos y LFW cerca de 1 h 45 min; Gradient Boosting ocupa casi todo ese tiempo.

`evaluar` agrega a cada carpeta `<embedding>_<ensamble>/` la matriz de confusión, los errores por identidad y las predicciones de TEST de cada búsqueda, y escribe `resumen_busquedas.csv` por base y en `resultados/piloto/`. `analizar` escribe en `resultados/piloto/analisis/` la comparación Grid vs Random, el mejor ensamble por representación, las figuras y `resumen.md` con los números para las cuatro preguntas del enunciado.

## Interfaz web

```bash
streamlit run app.py
```

Permite elegir la base, el embedding, el ensamble y la búsqueda, carga el pipeline entrenado y lo aplica a una foto de TEST. Muestra la foto, la identidad real, el ID predicho, si acertó y las probabilidades por clase. No reentrena nada. Usa las mismas carpetas que `main.py` (`resultados/piloto/` y `data/cache/`). Para desplegarla, `requirements.txt` lista las dependencias.
