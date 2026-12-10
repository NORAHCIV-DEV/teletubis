# GeoRisk AI: guía de entrega y reproducción

Entrega grupal de Minería de Datos, UNIFRANZ. Empieza por el [informe final en PDF](GEORISK_AI_DOCUMENTO_FINAL.pdf) y la [presentación](GEORISK_AI_PRESENTACION_FINAL.pdf). Este índice señala dónde verificar el código y los resultados sin mover carpetas ni confundir los protocolos.

## De la rúbrica al repositorio

| Lo que se solicita | Dónde comprobarlo |
| --- | --- |
| Introducción, problemática, reto y objetivos | [Informe PDF](GEORISK_AI_DOCUMENTO_FINAL.pdf#page=8), introducción y capítulo 1. |
| Marco teórico y metodología CRISP-DM | [Informe, capítulos 2 y 3](GEORISK_AI_DOCUMENTO_FINAL.pdf#page=15), [mapa CRISP-DM](../../README.md#mapa-crisp-dm-fase--archivo) y [notebook CRISP-DM histórico](../../Alerta_Deslizamientos_CRISP_DM.ipynb). |
| Exploración, calidad y preparación | [Notebook de análisis y sensibilidad](../../notebooks/Analisis_Sensibilidad_GeoRisk_AI.ipynb), [ficha de datos](../CIERRE_PROFESIONAL/DATASHEET.md) y [preprocesamiento](../../preprocesamiento_datos.py). |
| Modelo supervisado y comparación | [Entrenamiento del Random Forest servido](../../train_model.py), [script de evaluación](../../evaluacion_algoritmos.py) y [notebook A/B actual](../../notebooks/Evaluacion_Comparativa_AB.ipynb). El notebook comparativo de la raíz conserva sus salidas archivadas; para resultados actuales, usa el notebook A/B indicado. |
| Clusterización e interpretación | [Notebook H4 de K-Means](../../notebooks/H4_Entrega_KMeans_GeoRisk_AI.ipynb), [validación por K y estabilidad](../../validacion_kmeans.py) y [perfiles y límites](../INFORME_KMEANS_PARA_GITHUB.md). |
| Resultados, discusión, conclusiones y aplicación | [Informe, capítulos 4 a 6](GEORISK_AI_DOCUMENTO_FINAL.pdf#page=30) y [presentación](GEORISK_AI_PRESENTACION_FINAL.pdf). El prototipo es académico; no sustituye una alerta operativa ni un estudio de campo. |

## Cómo leer los resultados

1. **Calidad de origen.** A tiene 4.755 incoherencias en lluvia acumulada y B no presenta ninguna. Ambos contienen 10.000 filas, generadas por separado. No son mediciones pareadas.
2. **Predicción y costo del error.** En la regeneración documentada del Random Forest servido con B, accuracy = 60,15 %, F1 macro = 59,35 % y 378 falsos negativos entre 839 positivos del conjunto de prueba. Los falsos negativos muestran el riesgo de confiar en la exactitud global. Estas cifras son de datos sintéticos; no son las del experimento comparativo A/B.
3. **Perfiles y aplicación.** K-Means resume combinaciones de lluvia, relieve y otras características. Los perfiles sirven para orientar preguntas o priorizar análisis de campo, pero no indican dónde ocurrirá un deslizamiento. El [reanálisis geoclimático 2024–2025](../../datos_reales/FUENTES_Y_METODOLOGIA.json) es un ejercicio separado, sin etiquetas verificadas de deslizamientos.

## Reproducir la evaluación A/B

Desde la raíz del repositorio, en un entorno virtual con Python 3.11. En Linux usa el mismo archivo de bloqueo que [GitHub Actions](../../.github/workflows/evaluacion-ab.yml). En otros sistemas instala `requirements-evaluacion.txt` en vez del lock de Linux.

```bash
python -m pip install --require-hashes --only-binary=:all: -r requirements-evaluacion-linux-py311.lock
python -m pip check
python Dataset_10000_Bolivia_Sintetico.py
python Dataset_10000_Bolivia_Sintetico_B.py
python evaluacion_algoritmos.py
python validacion_kmeans.py
python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

source = Path("notebooks/Evaluacion_Comparativa_AB.ipynb")
target = Path("resultados_evaluacion/actual") / source.name
notebook = nbformat.read(source, as_version=4)
NotebookClient(
    notebook, timeout=600, kernel_name="python3",
    resources={"metadata": {"path": str(Path.cwd())}},
).execute()
nbformat.write(notebook, target)
PY
```

La regeneración escribe CSV, figuras, manifiestos y el notebook ejecutado en `resultados_evaluacion/actual/`. Usa los manifiestos para identificar versiones y particiones. Consulta la [evidencia versionada](../../resultados_evaluacion/LEEME.md) para contrastar los experimentos anteriores. Los notebooks históricos deben ejecutarse en una copia de trabajo separada si se quieren conservar sus salidas originales. El notebook CRISP-DM de la raíz espera artefactos serializados de su corrida original (por ejemplo, `modelo_deslizamientos.joblib`, `scaler.joblib` y `columnas_modelo.joblib`); un clon limpio no los trae. Consulta sus salidas guardadas como evidencia histórica y usa el flujo A/B anterior para una regeneración con el código actual.

### Regenerar la figura del reanálisis geoclimático

En el mismo entorno, ejecuta `python chart_reales.py`. Lee el [CSV versionado](../../datos_reales/georisk_bolivia_2024_2025_reanalisis.csv) con una ruta relativa al script y escribe `06_kmeans_datos_reales.png` en el directorio actual. No modifica el modelo servido por la API.
