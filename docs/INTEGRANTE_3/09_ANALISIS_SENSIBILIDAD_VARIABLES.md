# Análisis de sensibilidad de variables

## Método corregido

Cada variable se aumentó por una desviación estándar calculada solo en train y se recortó a sus límites. Una fila es físicamente válida únicamente si todas las lluvias son no negativas y anidadas (`24 h <= 3 días <= 7 días`), la pendiente está entre 0° y 90° y la humedad entre 0 % y 100 %. Para sensibilidad se excluyen y cuentan las filas del holdout originalmente incoherentes; siguen presentes en el EDA y el dataset A no se modifica. Una perturbación válida debe conservar toda la coherencia física y aumentar efectivamente la variable. Los valores sin cambio y rechazados se reportan por separado; el cambio medio de probabilidad se calcula solo sobre perturbaciones válidas. Estos resultados describen sensibilidad local, no correlación, importancia predictiva ni causalidad.

## Resultados de sensibilidad A/B

Cada modelo evaluó 2.000 filas de test por escenario y propuso una perturbación por fila y variable. En A, 954 filas de test eran originalmente incoherentes y quedaron excluidas del cálculo; siguen en el EDA y el CSV original no se alteró. B tuvo cero filas incoherentes. Los conteos por variable son iguales para ambos modelos:

| Escenario | Variable | Evaluadas / incoherentes originales | Propuestas | Recortadas | Válidas | Sin cambio | Rechazadas |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Precipitación 24 h | 2.000 / 954 | 2.000 | 939 | 1.046 | 0 | 954 |
| A | Precipitación 3 días | 2.000 / 954 | 2.000 | 880 | 1.046 | 0 | 954 |
| A | Precipitación 7 días | 2.000 / 954 | 2.000 | 0 | 1.046 | 0 | 954 |
| A | Pendiente | 2.000 / 954 | 2.000 | 3 | 1.046 | 0 | 954 |
| A | Humedad | 2.000 / 954 | 2.000 | 321 | 1.013 | 33 | 954 |
| B | Precipitación 24 h | 2.000 / 0 | 2.000 | 551 | 2.000 | 0 | 0 |
| B | Precipitación 3 días | 2.000 / 0 | 2.000 | 18 | 2.000 | 0 | 0 |
| B | Precipitación 7 días | 2.000 / 0 | 2.000 | 0 | 2.000 | 0 | 0 |
| B | Pendiente | 2.000 / 0 | 2.000 | 3 | 2.000 | 0 | 0 |
| B | Humedad | 2.000 / 0 | 2.000 | 320 | 1.962 | 38 | 0 |

El cambio medio de probabilidad se calcula solo en las filas válidas:

| Escenario | Variable | Árbol | Regresión logística |
|---|---|---:|---:|
| A | Precipitación 24 h | -0,0019 | -0,0041 |
| A | Precipitación 3 días | -0,0154 | -0,0021 |
| A | Precipitación 7 días | +0,0889 | +0,0581 |
| A | Pendiente | +0,0487 | +0,0664 |
| A | Humedad | +0,0406 | +0,0374 |
| B | Precipitación 24 h | -0,0028 | -0,0063 |
| B | Precipitación 3 días | +0,0076 | +0,0032 |
| B | Precipitación 7 días | +0,0619 | +0,0744 |
| B | Pendiente | +0,0658 | +0,0596 |
| B | Humedad | +0,0473 | +0,0487 |

Los promedios anteriores que incluían filas no verificadas se sustituyen por estos resultados restringidos. Se interpretan como sensibilidad local del modelo en observaciones físicamente coherentes.

## Importancia y coeficientes

El Árbol asignó sus mayores importancias a pendiente (0,1846) y precipitación 7d (0,1836), seguidas de elevación (0,1490) y humedad (0,1477). Regresión Logística presentó los mayores coeficientes numéricos estandarizados para pendiente (0,2779), precipitación 7d (0,2432) y humedad (0,1640). Estas medidas responden preguntas distintas y ninguna demuestra causalidad.

## Reproducibilidad y límites

La ejecución completa final se realizó con Python 3.11.5, pandas 2.1.4, NumPy 1.26.2, scikit-learn 1.3.2, matplotlib 3.8.2 y seaborn 0.13.0 dentro de un entorno virtual. `pip check` pasó. La sensibilidad física se informó para A y B en la salida final del notebook; sus registros se generan en el holdout de cada escenario y no son pareados.
