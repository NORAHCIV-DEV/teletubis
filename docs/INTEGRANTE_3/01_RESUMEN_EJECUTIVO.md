# Resumen ejecutivo — Integrante 3

## Alcance

Se realizó el EDA comparativo A/B, el análisis de sensibilidad con restricciones físicas y la evaluación de Árbol de Decisión y Regresión Logística con el mismo protocolo dentro de cada escenario. El notebook reproducible es [Analisis_Sensibilidad_GeoRisk_AI.ipynb](../../notebooks/Analisis_Sensibilidad_GeoRisk_AI.ipynb).

## Resultados principales

- Dataset: 10.000 filas y 13 columnas; 0 valores nulos y 0 filas duplicadas.
- Balance objetivo: 5.618 registros de clase 0 (56,18 %) y 4.382 de clase 1 (43,82 %).
- Partición estratificada: 8.000 observaciones para train y 2.000 para test, `random_state=42`.
- El escenario B tiene 10.000 registros, etiquetas 5.772/4.228 y cero incoherencias de acumulados. Las filas y etiquetas A/B no son pareadas.
- Mejor ROC-AUC en test: Regresión Logística, 0,6091. Mejor F1 y recall en test: Árbol de Decisión, 0,4541 y 0,4292, respectivamente.

| Modelo | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Árbol de Decisión | 0,5480 | 0,4821 | 0,4292 | 0,4541 | 0,5400 |
| Regresión Logística | 0,6010 | 0,5789 | 0,3265 | 0,4175 | 0,6091 |

En B, el Árbol obtuvo Accuracy 0,5385, F1 0,4191 y ROC-AUC 0,5270; Regresión Logística obtuvo 0,6215, 0,3900 y 0,6208. Las diferencias entre escenarios son descriptivas y no prueban mejora causal.

No hay un ganador para todos los criterios. En A, Regresión Logística ofrece mayor ROC-AUC, accuracy y precision; el Árbol de Decisión obtiene mayor recall y F1. En B, la logística obtiene mayor ROC-AUC, accuracy y precision; el árbol conserva mayor recall y F1. Los resultados son modestos y corresponden a una etiqueta sintética probabilística, no a eventos verificados en terreno.

## Recomendación

Mantener ambos modelos como comparación académica y no desplegar sus puntuaciones como alertas reales. La sensibilidad se limitó al dominio físico, y el notebook se ejecutó con las dependencias fijadas. Aún se requieren registros observados independientes, costos de error acordados y validación externa.
