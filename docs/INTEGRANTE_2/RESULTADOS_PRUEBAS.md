# Resultados de comprobación

## Ejecuciones locales

| Comprobación | Resultado |
|---|---|
| `python Dataset_10000_Bolivia_Sintetico.py` | A generado: 10.000 filas |
| `python Dataset_10000_Bolivia_Sintetico_B.py` | B generado: hash y etiquetas concuerdan con el manifiesto |
| `python preprocesamiento_datos.py` | 10.000 filas procesadas, 0 eliminadas, 0 lluvia incoherente |
| `python train_model.py` | Aprobado; accuracy 0,5885; F1 macro 0,5809 |
| `python train_kmeans.py` | Aprobado; k=4; silhouette 0,1817; 10.000 filas |
| `python -m pytest -q` | 31 aprobadas |
| `python -m pip check` | No se encontraron dependencias rotas |
| `python -m py_compile ...` | Aprobado para scripts Python cambiados |
| `git diff --check` | Aprobado |

Las pruebas incluyen nulos, cadenas no numéricas, infinitos, rangos, etiquetas, IDs, duplicados, categorías, precipitaciones, extremos plausibles, transformador fit/transform, serialización, grupos train/evaluación, K-Means sin etiquetas, reproducibilidad del generador y funciones de ruta de predicción e información.

## API

Las funciones de rutas de `/predecir`, `/info` y `/segmentacion` se ejercitaron en pruebas con artefactos generados; las entradas incoherentes y categorías desconocidas retornan error 422. La comprobación HTTP real mediante Uvicorn no concluyó en este entorno, así que no se marca como verificada a través de red. No hay prueba de `GET /resultados`: no está implementado en la rama.

## Frontend y CI

No se pudo ejecutar `npm ci` ni `npm run build` en el entorno local porque `npm` no está instalado. GitHub Actions sí completó ambos jobs con éxito en el commit `ba7529e0ca6bf23276a685fb04fac1f56f188395` (workflow `CI`, run `46317000387`): `pruebas-python` y `build-frontend`, incluyendo `npm ci` y `npm run build`.

## Comparación RF

Los resultados de escenario A y B, incluidas matrices de confusión y análisis de sensibilidad con winsorización, están en [COMPARACION_CALIDAD_DATOS.md](COMPARACION_CALIDAD_DATOS.md). A y B usan la misma regla de partición y semilla. Sus predictores y etiquetas no son idénticos porque B corrige la generación de lluvia, por lo que la comparación no separa causalmente el efecto del preprocesamiento.

## Pendiente de revisión externa

El servicio K-Means, API, documentación y pruebas quedan sujetos a revisión de los responsables del resto de componentes. No se modifica ni se reemplaza su trabajo en otras ramas.
