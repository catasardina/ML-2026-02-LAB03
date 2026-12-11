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
