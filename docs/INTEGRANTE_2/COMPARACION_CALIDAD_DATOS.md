# Comparación de calidad y modelos: escenarios A/B

Ejecución reproducible con semilla 42, 10.000 filas por escenario, validación determinista, `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, Random Forest de hiperparámetros fijos y ajuste de preprocesamiento solo en entrenamiento.

**Lectura:** B cambia la generación de lluvia y, por tanto, el índice y las etiquetas resultantes. Las métricas describen estos dos datos sintéticos; no aíslan causalmente el efecto de la limpieza. Cada escenario conserva su partición derivada de la misma regla, pero los grupos de predictores pueden variar.

## Calidad y precipitación

| Medida | A original | B coherente |
|---|---:|---:|
| Filas | 10000 | 10000 |
| Etiqueta 0 / 1 | 5618 / 4382 | 5772 / 4228 |
| Filas incoherentes | 4755 (47.55%) | 0 (0.0%) |
| Eventos con lluvia 7d >= 500 mm | 1204 | 1008 |

| Variable | A media / p95 / max | B media / p95 / max |
|---|---:|---:|
| precipitacion_24h_mm | 14.99 / 45.07 / 137.09 | 15.06 / 45.88 / 138.37 |
| precipitacion_3d_mm | 44.95 / 134.79 / 410.61 | 45.06 / 94.31 / 209.89 |
| precipitacion_7d_mm | 179.73 / 645.48 / 2066.28 | 221.50 / 675.86 / 1232.93 |

## Random Forest (estrategia predefinida sin winsorización)

| Métrica | A | B |
|---|---:|---:|
| Accuracy | 0.5705 | 0.5885 |
| Balanced accuracy | 0.5643 | 0.5816 |
| Precision | 0.5102 | 0.5124 |
| Recall | 0.5143 | 0.5373 |
| F1 binario | 0.5122 | 0.5246 |
| F1 macro | 0.5643 | 0.5809 |
| ROC-AUC | 0.5870 | 0.6088 |
| Brier score | 0.2440 | 0.2392 |
| Falsos positivos | 433 | 432 |
| Falsos negativos | 426 | 391 |

| Matriz de confusión (TN FP / FN TP) | A | B |
|---|---|---|
| Valores | [[690, 433], [426, 451]] | [[723, 432], [391, 454]] |

Se ejecuta además la sensibilidad con winsorización de cuantiles 1%/99%, ajustada solo en train. El modelo desplegado se fija a priori sin winsorización para conservar extremos plausibles; el holdout no decide la estrategia.

| Escenario | Eventos lluvia 7d >=500 antes | Después de límites train 1%-99% |
|---|---:|---:|
| A | 1204 | 1204 |
| B | 1008 | 1008 |

| Escenario | Lluvia 7d p95 original / winsorizada | Lluvia 7d máximo original / winsorizada |
|---|---:|---:|
| A | 645.48 / 645.48 | 2066.28 / 948.25 |
| B | 675.86 / 675.86 | 1232.93 / 965.76 |

## Métricas de sensibilidad por estrategia

| Escenario | Estrategia | Accuracy | F1 macro | F1 binario | Recall | FN | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| A | sin_winsorizacion | 0.5705 | 0.5643 | 0.5122 | 0.5143 | 426 | 0.5870 |
| A | con_winsorizacion_ajustada_en_train | 0.5735 | 0.5671 | 0.5145 | 0.5154 | 425 | 0.5892 |
| B | sin_winsorizacion | 0.5885 | 0.5809 | 0.5246 | 0.5373 | 391 | 0.6088 |
| B | con_winsorizacion_ajustada_en_train | 0.5885 | 0.5811 | 0.5256 | 0.5396 | 389 | 0.6109 |

Los eventos extremos continúan en los datos originales; su reducción en la variante winsorizada es un análisis de sensibilidad.
