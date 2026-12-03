# Análisis de sensibilidad de variables

## Método corregido

Se propuso aumentar una variable por fila en una desviación estándar calculada exclusivamente con train. Antes de predecir, los valores se restringieron al dominio físico: lluvia 24 h no supera la acumulada de 3 días, lluvia 3 días no supera la de 7 días, pendiente no supera 90° y humedad no supera 100 %. La lluvia de 7 días no tiene un máximo físico fijado por el simulador. Se contaron por separado los valores propuestos fuera de dominio (recortados) y las filas que conservaron un cambio efectivo. Los resultados describen sensibilidad local del modelo; no son correlaciones, importancia predictiva ni efectos causales.

## Cambio medio en probabilidad positiva

| Variable aumentada en +1 desviación estándar | Incremento (unidad) | Árbol | Regresión Logística |
|---|---:|---:|---:|
| Precipitación 24 h | 14,7626 mm | -0,0062 | -0,0018 |
| Precipitación 3 días | 44,2340 mm | -0,0109 | -0,0010 |
| Precipitación 7 días | 215,2328 mm | +0,0781 | +0,0581 |
| Pendiente | 14,8457° | +0,0481 | +0,0664 |
| Humedad del suelo | 19,3958 puntos porcentuales | +0,0318 | +0,0391 |

Para el Árbol, el cambio absoluto medio de probabilidad fue 0,0961 para lluvia 24h, 0,1032 para lluvia 3d, 0,2407 para lluvia 7d, 0,2712 para pendiente y 0,2041 para humedad. La respuesta local del árbol puede no ser monótona por sus divisiones discretas; por eso cambios medios pequeños o negativos no contradicen sus importancias de características.

## Cambio de proporción de predicciones positivas

| Modelo | Base | +1 DE precip. 7d | +1 DE pendiente | +1 DE humedad |
|---|---:|---:|---:|---:|
| Árbol de Decisión | 43,70 % | 54,15 % | 52,45 % | 48,85 % |
| Regresión Logística | 24,70 % | 45,90 % | 49,65 % | 35,65 % |

| Variable | Valores fuera de dominio recortados por modelo | Filas con perturbación efectiva por modelo |
|---|---:|---:|
| Precipitación 24 h | 939 | 2.000 |
| Precipitación 3 días | 880 | 2.000 |
| Precipitación 7 días | 0 | 2.000 |
| Pendiente | 3 | 2.000 |
| Humedad | 321 | 1.948 |

Los conteos por modelo son idénticos. Las perturbaciones recortadas se mantienen dentro del dominio; no se interpretan como el incremento completo de una desviación estándar. Las variables con mayores cambios observados siguen siendo precipitación 7d, pendiente y humedad, pero los valores son específicos a estos modelos y datos sintéticos.

## Sensibilidad en escenario B

| Variable | Árbol: cambio medio | Regresión Logística: cambio medio | Valores fuera de dominio recortados |
|---|---:|---:|---:|
| Precipitación 24 h | -0,0028 | -0,0063 | 551 |
| Precipitación 3 días | +0,0076 | +0,0032 | 18 |
| Precipitación 7 días | +0,0619 | +0,0744 | 0 |
| Pendiente | +0,0658 | +0,0596 | 3 |
| Humedad | +0,0464 | +0,0478 | 320 |

Se conservaron 2.000 cambios válidos por variable salvo humedad, con 1.962, debido al límite de 100 %. Los valores fuera de dominio recortados son iguales para ambos modelos dentro de cada escenario.

## Importancia y coeficientes

El Árbol asignó sus mayores importancias a pendiente (0,1846) y precipitación 7d (0,1836), seguidas de elevación (0,1490) y humedad (0,1477). Regresión Logística presentó los mayores coeficientes numéricos estandarizados para pendiente (0,2779), precipitación 7d (0,2432) y humedad (0,1640). Estas medidas responden preguntas distintas y ninguna demuestra causalidad.

## Reproducibilidad y límites

La ejecución completa final se realizó con Python 3.11.5, pandas 2.1.4, NumPy 1.26.2, scikit-learn 1.3.2, matplotlib 3.8.2 y seaborn 0.13.0 dentro de un entorno virtual. `pip check` pasó. La sensibilidad física se informó para A y B en la salida final del notebook; sus registros se generan en el holdout de cada escenario y no son pareados.
