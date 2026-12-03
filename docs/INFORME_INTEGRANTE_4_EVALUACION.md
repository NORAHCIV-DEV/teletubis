# Actualización administrativa del protocolo — pendiente de revisión externa

Los resultados y cifras del informe original que sigue corresponden **al escenario A histórico** del commit `762c707000550cb10707a8caa64f2179ce6e87d1`, no al servicio integrado. Se conservan como evidencia histórica. No usar sus cifras como resultados del protocolo actualizado.

La corrección del administrador mantiene los estimadores originales y la validación 5×3. Se ajusta GeoRiskPreprocessor dentro de cada fold; SMOTE se aplica solo al entrenamiento de los clasificadores no triviales. La referencia constante no se remuestrea. Es una comparación académica común, distinta de la partición StratifiedGroupKFold y de los artefactos del servicio. SMOTE puede generar dummies fraccionarias.

La prueba t corregida usa el promedio de las razones validación/entrenamiento de los folds reales y 14 grados de libertad en 5×3. Se contrastan los diez pares planificados y se aplica Holm por escenario. Intervalos de confianza de diferencias son aproximados, no ajustados; ausencia de significación no implica equivalencia. El mejor promedio de CV es descriptivo. La tabla de diez pares `comparacion_todos_los_pares.csv` es la inferencia principal; `comparacion_estadistica.csv` conserva la comparación exploratoria de la mejor media contra las otras cuatro, sin valor confirmatorio. A/B no son pareados.

K-Means usa el preprocesamiento integrado sin winsorización, etiquetas solo para interpretación; K=4 se mantiene por decisión académica e interpretabilidad, no por superioridad matemática. Se comparan K=2..8; estabilidad de diez semillas en K=4 y veinte submuestras comunes por K, con escalado reajustado por submuestra después de preparar el conjunto completo; para la comparación por semillas se mantiene la transformación fija. No es una evaluación fuera de muestra. Silhouette se estima sobre 4.000 puntos con semilla fija. Los resultados actuales se generan en `resultados_evaluacion/actual/A/` y `resultados_evaluacion/actual/B/`; los CSV/PNG originales de la raíz se conservan en el historial del commit 762c707, conforme a la reorganización publicada por Clareth en 32b260f.

Comandos desde la raíz con Python 3.11 en Linux x86-64:

```bash
python -m pip install --require-hashes --only-binary=:all: -r requirements-evaluacion-linux-py311.lock
python -m pip check
python Dataset_10000_Bolivia_Sintetico.py
python Dataset_10000_Bolivia_Sintetico_B.py
python evaluacion_algoritmos.py
python validacion_kmeans.py
python -m nbconvert --to notebook --execute notebooks/Evaluacion_Comparativa_AB.ipynb --output-dir=resultados_evaluacion/actual --ExecutePreprocessor.timeout=600
```

El archivo `requirements-evaluacion.txt` declara las dependencias directas de la evidencia. El lock de evaluación añade las dependencias del notebook al lock de pruebas para Linux x86-64 y Python 3.11; ambos fijan versiones transitivas y hashes de las distribuciones.

El notebook del Integrante 4 conserva las salidas guardadas al corte `1f89997`; el notebook A/B lee las salidas de la ejecución vigente. El comando sin opciones ejecuta A y B; ambos scripts también aceptan `--scenario A` o `--scenario B`. Ninguna modalidad reemplaza las evidencias versionadas en `resultados_evaluacion/escenario_A`, `escenario_B` ni `historico_v1`. La ejecución completa y las métricas nuevas deben verificarse antes de aprobar este PR.

---

# Informe Integrante 4 – Evaluación comparativa de algoritmos y validación de K-Means

**Proyecto:** GeoRisk AI (alerta de deslizamientos en Bolivia) · **Fecha:** 3 dic 2026

| Campo | Detalle |
|---|---|
| Rol | Integrante 4 – Responsable de evaluación de algoritmos |
| Nombre completo | Clareth Machicado Huanca |
| Usuario de GitHub | `@clarethmachicadohuanca73-collab` |
| Rama | `feat/comparacion-algoritmos` (creada desde `develop`) |
| Destino del Pull Request | `develop` |
| Revisor | `@JADDE2005` (Integrante 3, según la matriz de revisiones cruzadas) |

**Alcance:** se **evalúan** los modelos tal como están definidos en el repositorio. No se modifican hiperparámetros, `train_model.py`, `train_kmeans.py`, `kmeans_service.py` ni la API; eso corresponde a otros integrantes.

**Diferencia con el Integrante 3:** su PR #4 compara árbol de decisión y regresión logística entre el dataset original y el corregido (análisis de sensibilidad). Este aporte compara **los cinco modelos supervisados del proyecto**, incluidos los dos Random Forest y un modelo de referencia, sobre el mismo dataset, con validación cruzada repetida y prueba estadística. Además valida K-Means. Los dos trabajos se complementan.

## 1. Archivos del aporte

| Archivo | Para qué sirve |
|---|---|
| `evaluacion_algoritmos.py` | Comparación de clasificadores: datos, validación, métricas, prueba estadística, tablas y gráficos |
| `validacion_kmeans.py` | Validación de K-Means: métricas por K, estabilidad y perfiles |
| `Evaluacion_Comparativa_Algoritmos.ipynb` | Notebook explicado y ejecutado de principio a fin (27 celdas, 0 errores) |
| `resultados_evaluacion/` | 9 tablas (CSV) y 5 gráficos (PNG) generados por los scripts |
| `tests/test_evaluacion.py` | 6 pruebas automáticas (4 de la comparación y 2 de K-Means) |
| `docs/INFORME_INTEGRANTE_4_EVALUACION.md` | Este informe |

## 2. Algoritmos identificados (tarea 4.1)

| Algoritmo | Origen | Hiperparámetros (sin modificar) |
|---|---|---|
| Referencia: siempre "No ocurre" | Piso de comparación, no es un modelo del proyecto | — |
| Regresión logística | Notebook CRISP-DM, sección 8 | `max_iter=1000`, `random_state=42` |
| Árbol de decisión | `Modelo de Arboles de Decision.md` | `max_depth=5`, `min_samples_leaf=15` |
| Random Forest anterior (prof. 10) | `train_model.py` antes del PR #2 | 100 árboles, `max_depth=10`, `class_weight="balanced"` |
| Random Forest actual (Gini, prof. 5) | `train_model.py` actual de `develop` (PR #2); es el que sirve la API | 100 árboles, Gini, `max_depth=5`, `min_samples_split=10`, `class_weight="balanced"` |
| K-Means (K = 4) | `kmeans_service.py` / `train_kmeans.py` | `n_init=10`, `random_state=42`, seis variables estandarizadas |

K-Means es no supervisado (no usa la variable objetivo), así que no admite exactitud, recall ni F1. Se valida aparte, en la sección 7.

## 3. Métricas (tareas 4.2 y 4.3)

- **F1-macro** (principal): desempeño general, con las dos clases con el mismo peso.
- **Recall de "Ocurre"** (principal para alertas): un falso negativo es no avisar a la población.
- Complementarias: precisión, F1 de "Ocurre" y ROC-AUC.
- La exactitud es secundaria: el 56,2 % de los registros no tiene deslizamiento, así que un modelo que siempre diga "No ocurre" ya acierta 56,2 %.
- K-Means: inercia (WCSS), Silhouette, Davies-Bouldin, Calinski-Harabasz e índice de Rand ajustado (ARI) para la estabilidad.

## 4. Validación y condiciones iguales (tareas 4.4 y 4.5)

1. Separación 80/20 estratificada con `random_state=42` (la de `train_model.py`).
2. Escalado y SMOTE dentro de un `Pipeline`, ajustados solo con el entrenamiento de cada pliegue (sin data leakage). Se excluyen `id_registro`, `score_riesgo_bruto` e `indice_riesgo_deslizamiento`.
3. Validación cruzada estratificada repetida: 5 pliegues × 3 repeticiones = 15 evaluaciones por modelo, con los mismos pliegues para todos.
4. Prueba final única sobre los 2.000 registros que nunca se usaron.
5. Comparación estadística con la prueba t pareada corregida para validación cruzada repetida (Nadeau y Bengio).
6. Entorno: Python 3.11 con las versiones de `requirements.txt` (scikit-learn 1.3.2, imbalanced-learn 0.11.0, pandas 2.1.4, matplotlib 3.8.2), las mismas que usa la integración continua.

## 5. Resultados de la comparación (tarea 4.6)

**Validación cruzada (media de 15 pliegues):**

| Modelo | Exactitud | Precisión | Recall | F1-macro | ROC-AUC |
|---|---|---|---|---|---|
| Referencia (siempre "No ocurre") | 0,562 | 0,000 | 0,000 | 0,360 | 0,500 |
| Regresión logística | 0,574 | 0,513 | 0,551 | **0,570** | **0,604** |
| Árbol de decisión | 0,549 | 0,491 | 0,609 | 0,544 | 0,576 |
| Random Forest anterior (prof. 10) | 0,559 | 0,497 | 0,553 | 0,556 | 0,586 |
| Random Forest actual (Gini, prof. 5) | 0,562 | 0,500 | 0,579 | 0,560 | 0,596 |

**Prueba final (2.000 registros):**

| Modelo | Exactitud | Recall | F1-macro | Falsos negativos (de 876) |
|---|---|---|---|---|
| Regresión logística | 0,583 | 0,553 | **0,579** | 392 |
| Árbol de decisión | 0,590 | 0,470 | 0,576 | 464 |
| Random Forest anterior (prof. 10) | 0,575 | 0,529 | 0,570 | 413 |
| Random Forest actual (Gini, prof. 5) | 0,579 | **0,563** | 0,576 | **383** |

**Comparación estadística** (regresión logística, la mejor por F1-macro en validación cruzada, contra cada uno):

| Comparado con | Diferencia en F1-macro | p-valor | ¿Significativa? |
|---|---|---|---|
| Referencia | 0,211 | < 0,001 | Sí |
| Árbol de decisión | 0,027 | 0,119 | No |
| Random Forest anterior (prof. 10) | 0,014 | 0,071 | No |
| Random Forest actual (Gini, prof. 5) | 0,010 | 0,090 | No |

Gráficos: `grafico_1_metricas_principales.png`, `grafico_2_dispersion_pliegues.png` y `grafico_3_matrices_confusion.png`.

## 6. Justificación (tarea 4.7)

- Los cuatro modelos reales superan claramente a la referencia (F1-macro de 0,544 a 0,570 contra 0,360).
- Por el criterio definido, el algoritmo con mejores resultados es la **regresión logística** (mayor F1-macro, ROC-AUC y precisión en validación cruzada, y mayor F1-macro en la prueba final).
- **Su ventaja no es estadísticamente significativa** (p > 0,05 frente a todos). En la prueba final, el mejor y el peor modelo están separados por menos de un punto (0,570 a 0,579). En la práctica, regresión logística y Random Forest rinden igual en estos datos.
- **El cambio del PR #2 (profundidad 10 → 5) no empeoró el Random Forest:** el actual iguala o supera al anterior en todas las métricas, y es el que más deslizamientos detecta en la prueba final (383 no detectados). Mantenerlo en la API es razonable.
- El árbol de decisión es el menos confiable: tiene el mejor recall en validación cruzada (0,609), pero con una desviación de 0,105 entre pliegues, y cae a 0,470 en la prueba final.
- Los modelos detectan solo cerca de 55 de cada 100 deslizamientos. Para detectar más, la palanca es el umbral de decisión, no el algoritmo; debe probarse con datos reales.

## 7. Validación de K-Means

| K | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI en submuestras (media ± desv.) |
|---|---|---|---|---|
| 2 | **0,232** | 1,810 | 1.470,5 | 0,597 ± 0,499 |
| 3 | 0,153 | 2,035 | 1.551,1 | 0,890 ± 0,228 |
| **4 (sistema)** | 0,164 | 1,794 | 1.571,8 | 0,783 ± 0,196 |
| 5 | 0,175 | 1,593 | **1.644,7** | **0,972 ± 0,013** |
| 6 | 0,160 | 1,495 | 1.591,9 | 0,734 ± 0,121 |

Davies-Bouldin sigue bajando hasta K = 7 (1,420). Detalle de K = 7 y K = 8 en `kmeans_metricas_por_k.csv`.

**Perfiles con K = 4** (tasa general de deslizamiento: 43,8 %):

| Grupo | Registros | Lluvia 7 días (mm) | Elevación (m) | Deslizamientos |
|---|---|---|---|---|
| Saturación por lluvia acumulada | 1.295 | 655,0 | 2.801 | **57,8 %** |
| Valles de menor elevación | 3.706 | 104,4 | 1.619 | 40,8 % |
| Lluvia reciente de alta intensidad | 1.381 | 128,1 | 2.714 | 42,7 % |
| Altiplano de gran elevación | 3.618 | 106,6 | 3.936 | 42,3 % |

Conclusiones:

- **La estructura de grupos es débil:** el Silhouette de K = 4 es 0,164 (por debajo de 0,25 los grupos se solapan bastante). Es esperable con datos sintéticos de variables casi independientes.
- **Ninguna métrica marca K = 4 como óptimo, y no coinciden entre sí** (Silhouette prefiere 2, Calinski-Harabasz 5 y Davies-Bouldin 7).
- **K = 2 tiene el mejor Silhouette, pero es el menos estable:** según la submuestra da la misma partición o una completamente distinta (ARI de 0,001 a 1). Elegirlo solo por Silhouette sería un error.
- **K = 5 es el más estable** (ARI 0,972 ± 0,013) y el mejor por Calinski-Harabasz: es el candidato si se busca robustez.
- **K = 4 tiene estabilidad media.** Con 10 semillas, 9 dan la misma partición (ARI ≥ 0,987); la semilla 5 cae en una solución peor (ARI 0,602, inercia 40.807 contra 40.768). Con submuestras, el ARI medio es 0,783.
- **Los grupos se forman por lluvia acumulada y elevación.** La pendiente (29,8°–30,9°) y la humedad (59,5 %–59,9 %) casi no cambian entre grupos. Los nombres de los perfiles son coherentes.
- **Solo "Saturación por lluvia acumulada" se asocia con más deslizamientos** (57,8 % frente a 43,8 %). La asociación es significativa (chi-cuadrado = 119,85, gl = 3, p < 0,001) pero débil (V de Cramér = 0,11). Los perfiles complementan al clasificador; no son alertas.
- **Recomendación:** mantener K = 4 es válido como decisión de comunicación (cuatro perfiles, como en H4), pero hay que documentar que no es un óptimo estadístico. Si se busca robustez, conviene evaluar K = 5. El cambio no se hizo en este aporte porque corresponde al equipo.

Gráficos: `grafico_4_kmeans_metricas_por_k.png` y `grafico_5_kmeans_estabilidad.png`.

## 8. Reproducibilidad (tarea 4.8)

- `python evaluacion_algoritmos.py --verificar` ejecuta la comparación completa dos veces y confirma que los resultados son idénticos.
- Los 9 CSV generados por el notebook y por los scripts ejecutados por separado son idénticos byte a byte.
- Semilla fija (42) en la separación, los pliegues, SMOTE, los modelos, K-Means, la muestra de Silhouette y las submuestras.
- `python -m pytest -q`: 10 pruebas pasan (6 de este aporte y 4 del proyecto) con Python 3.11 y las versiones de `requirements.txt`.
- El notebook se ejecutó completo (Restart & Run All) con esas versiones, sin errores.
- Se corrigió un error que impedía generar los gráficos dentro del notebook con matplotlib 3.8.2 (la versión del proyecto): el código forzaba un cambio de motor gráfico. Ahora solo lo cambia fuera de Jupyter.

Para reproducir:

```bash
python Dataset_10000_Bolivia_Sintetico.py
python evaluacion_algoritmos.py --verificar
python validacion_kmeans.py
```

## 9. Limitaciones

- Datos sintéticos: el objetivo se generó con azar (`binomial`), por eso ningún modelo supera un ROC-AUC de 0,61, y las variables casi independientes explican el Silhouette bajo de K-Means.
- Si el Integrante 2 corrige el generador de datos o el Integrante 1 cambia el Random Forest, hay que volver a ejecutar los scripts. Están preparados para eso.
- El Silhouette se calcula sobre una muestra fija de 4.000 registros (el cálculo completo es lento); la diferencia con el H4 es menor a 0,003.

## 10. Commits y Pull Request (tareas 4.9 y 4.10)

Commits en la rama `feat/comparacion-algoritmos`, subidos desde la cuenta personal:

| Commit | Contenido |
|---|---|
| `feat(evaluacion): agregar modulo de evaluacion` | `evaluacion_algoritmos.py` (primera versión) |
| `feat(evaluacion): actualizar comparacion y validar k-means` | `evaluacion_algoritmos.py` actualizado, `validacion_kmeans.py`, notebook y `resultados_evaluacion/` |
| `test(evaluacion): agregar pruebas de comparacion y k-means` | `tests/test_evaluacion.py` |
| `docs(evaluacion): agregar informe del integrante 4` | Este informe |

| Elemento del Pull Request | Valor |
|---|---|
| Base | `develop` |
| Compare | `feat/comparacion-algoritmos` |
| Título | `feat(evaluacion): incorporar comparacion de algoritmos y validacion de k-means` |
| Revisor | `@JADDE2005` |

**Descripción del Pull Request:**

> **Qué agrega:** una evaluación comparativa y reproducible de los cinco modelos supervisados del proyecto (regresión logística, árbol de decisión, Random Forest anterior y actual, y un modelo de referencia), más la validación técnica de la segmentación K-Means. No modifica hiperparámetros, entrenamiento ni API.
>
> **Cómo:** validación cruzada estratificada repetida (5×3) con escalado y SMOTE dentro de cada pliegue, prueba final única y prueba t corregida. Para K-Means: K de 2 a 8 con cuatro métricas, estabilidad frente a 10 semillas y 20 submuestras (ARI), y prueba chi-cuadrado contra la ocurrencia.
>
> **Resultados:** ningún clasificador es significativamente mejor (p > 0,05); la regresión logística tiene el F1-macro más alto (0,570 en validación cruzada) y el Random Forest actual detecta más deslizamientos en la prueba final (383 no detectados de 876). El cambio a profundidad 5 del PR #2 no empeoró el modelo. En K-Means, K = 4 no es un óptimo estadístico (Silhouette 0,164, estabilidad media); K = 5 es el más estable.
>
> **Evidencia:** `python -m pytest -q` → 10 pruebas pasan con Python 3.11 y `requirements.txt`. Notebook ejecutado con Restart & Run All, sin errores. `python evaluacion_algoritmos.py --verificar` → resultados idénticos en dos ejecuciones. No se incluyen datasets, modelos ni secretos.
