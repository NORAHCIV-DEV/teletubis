# Evaluación — Regresión Logística

## Configuración

Se ajustó `LogisticRegression(max_iter=2000, random_state=42)` dentro de un pipeline que imputa, estandariza las seis variables numéricas y aplica One-Hot Encoding a las tres categóricas. La partición y folds son idénticos a los del Árbol.

## Métricas

| Métrica | Test | CV media | CV desviación estándar |
|---|---:|---:|---:|
| Accuracy | 0,6010 | 0,5843 | 0,0098 |
| Precision | 0,5789 | 0,5462 | 0,0212 |
| Recall | 0,3265 | 0,3046 | 0,0122 |
| F1-Score | 0,4175 | 0,3910 | 0,0141 |
| ROC-AUC | 0,6091 | 0,6024 | 0,0076 |
| Balanced Accuracy | 0,5707 | 0,5535 | 0,0098 |
| F1 macro | 0,5570 | 0,5377 | 0,0104 |
| Average Precision | 0,5397 | 0,5393 | 0,0121 |

## Matriz de confusión de test

| | Predice 0 | Predice 1 |
|---|---:|---:|
| Real 0 | 916 | 208 |
| Real 1 | 590 | 286 |

El modelo no detectó 590 de los 876 positivos del test (67,4 % de falsos negativos sobre los positivos). Tuvo menos falsos positivos que el Árbol (208 frente a 404) y también menos verdaderos positivos (286 frente a 376).

La validación cruzada corresponde a Regresión Logística y usa folds estratificados sobre train. Accuracy: media 0,5843, desviación estándar 0,0098; Precision positiva: 0,5462, 0,0212; Recall positivo: 0,3046, 0,0122; F1 binario: 0,3910, 0,0141.

## Escenario B

Con la misma configuración y protocolo, B obtuvo en test Accuracy 0,6215, Balanced Accuracy 0,5767, Precision positiva 0,6127, Recall positivo 0,2861, F1 binario 0,3900, F1 macro 0,5578, ROC-AUC 0,6208 y Average Precision 0,5532. La matriz de confusión fue TN=1.001, FP=153, FN=604, TP=242.

CV B, media ± desviación estándar: Accuracy 0,6120 ± 0,0028; Balanced Accuracy 0,5690 ± 0,0030; Precision 0,5828 ± 0,0091; Recall 0,2904 ± 0,0148; F1 binario 0,3873 ± 0,0120; F1 macro 0,5517 ± 0,0051; ROC-AUC 0,6201 ± 0,0112; Average Precision 0,5465 ± 0,0119. Los IDs de cada split y los hashes completos están registrados en la salida del notebook. A y B no son pareados.

## Coeficientes

Los coeficientes de las variables numéricas en su escala estandarizada más altos fueron pendiente (0,2779), precipitación 7d (0,2432) y humedad (0,1640). Para categorías, cada coeficiente compara con la categoría de referencia definida por `drop='first'`. Son relaciones aprendidas por el clasificador, no efectos causales.

## Interpretación

En A, Regresión Logística obtuvo ROC-AUC 0,6091; en B, 0,6208. Las observaciones y etiquetas se generaron de forma independiente en cada escenario, así que esta diferencia no demuestra mejora causal ni generalización a datos reales. El recall fue bajo en ambos holdouts.
