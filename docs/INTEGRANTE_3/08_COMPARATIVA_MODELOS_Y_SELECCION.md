# Comparativa y selección de modelos

## Escenarios y protocolo

Los dos escenarios se evaluaron por separado con semilla 42, holdout estratificado 80/20, los mismos nueve predictores y los mismos pipelines e hiperparámetros. La validación cruzada usa cinco folds estratificados solo dentro de train; los transformadores se ajustan en cada fold. Las filas y etiquetas de A y B fueron generadas de forma independiente, por lo que la evaluación A/B no está pareada.

Este protocolo corresponde al experimento académico del notebook para Árbol y Regresión Logística. El Random Forest servido usa su propia partición generada por `train_model.py` con `StratifiedGroupKFold(n_splits=5)` y grupos de registros equivalentes, para evitar que observaciones agrupadas queden a ambos lados. Las métricas de ambos protocolos no son directamente comparables porque usan particiones distintas. El holdout del notebook se usa para informar el resultado fijado del experimento; no se ajustan hiperparámetros ni se seleccionan modelos con ese holdout.

## Evaluación en test

| Modelo | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Árbol de Decisión | 0,5480 | 0,4821 | **0,4292** | **0,4541** | 0,5400 |
| Regresión Logística | **0,6010** | **0,5789** | 0,3265 | 0,4175 | **0,6091** |
| Árbol de Decisión B | 0,5385 | 0,4482 | 0,3936 | 0,4191 | 0,5270 |
| Regresión Logística B | 0,6215 | 0,6127 | 0,2861 | 0,3900 | 0,6208 |

El Árbol produjo TN=720, FP=404, FN=500, TP=376. Regresión Logística produjo TN=916, FP=208, FN=590, TP=286. En B, el Árbol produjo TN=744, FP=410, FN=513, TP=333; Regresión Logística produjo TN=1.001, FP=153, FN=604, TP=242. Los splits usan igual protocolo pero contienen observaciones distintas.

## Validación cruzada (media ± desviación estándar)

| Métrica | Árbol de Decisión | Regresión Logística |
|---|---:|---:|
| Accuracy | 0,5309 ± 0,0165 | 0,5843 ± 0,0098 |
| Precision | 0,4625 ± 0,0193 | 0,5462 ± 0,0212 |
| Recall | 0,4310 ± 0,0180 | 0,3046 ± 0,0122 |
| F1-Score | 0,4461 ± 0,0165 | 0,3910 ± 0,0141 |
| ROC-AUC | 0,5304 ± 0,0092 | 0,6024 ± 0,0076 |
| ROC-AUC B | 0,5259 ± 0,0147 | 0,6201 ± 0,0112 |
| F1 binario B | 0,4267 ± 0,0161 | 0,3873 ± 0,0120 |

## Decisión

Si el criterio es el ordenamiento de probabilidades, Regresión Logística obtuvo mayor ROC-AUC en ambos escenarios. En A, el Árbol tuvo mayor recall y F1; en B también superó a Regresión Logística en recall y F1, mientras que la logística generó menos falsos positivos. Estas diferencias son descriptivas entre datasets independientes y no acreditan una mejora causal. No se recomienda seleccionar un modelo para despliegue: faltan costos acordados, datos observados y validación externa. El notebook guarda distribuciones A/B, correlaciones, tasas departamentales, métricas y hashes de los splits.
