# Informe Integrante 4 – Evaluación comparativa de algoritmos y validación de K-Means

**Proyecto:** GeoRisk AI (alerta de deslizamientos en Bolivia) · **Versión:** 2.2 (corrección tras la auditoría del administrador y la revisión de JADDE2005) · **Fecha:** 3 dic 2026

| Campo | Detalle |
|---|---|
| Rol | Integrante 4 – Responsable de evaluación de algoritmos |
| Nombre completo | Clareth Machicado Huanca |
| Usuario de GitHub | `@clarethmachicadohuanca73-collab` |
| Rama | `feat/comparacion-algoritmos` |
| Pull Request | #7 hacia `develop` |
| Revisores | `@NORAHCIV-DEV` y `@JADDE2005` |

**Alcance:** se **evalúan** las configuraciones existentes. No se modifican hiperparámetros, `train_model.py`, `train_kmeans.py`, `kmeans_service.py` ni la API.

## 1. Correcciones realizadas (respuesta a la auditoría)

| Observación del administrador | Corrección |
|---|---|
| Rama desactualizada respecto a `develop` | La rama se actualiza con `develop` (PR #5 y #6) mediante "Update branch" (merge, sin *force push*). Con `develop` nuevo, una prueba anterior de K-Means fallaba; quedó corregida |
| `pd.get_dummies` antes de la separación | Se eliminó. Ahora `Pipeline(GeoRiskPreprocessor → SMOTE → modelo)`: imputación, codificación, escalado y balanceo se ajustan solo con el entrenamiento de cada pliegue. Hay una prueba que lo demuestra |
| Usar el contrato del nuevo preprocesamiento | Se usan `validate_and_clean_dataset` (reglas deterministas) y `GeoRiskPreprocessor` del Integrante 2 |
| ¿SMOTE para todos es el protocolo correcto? | Se mantiene como protocolo común y se agrega un análisis de sensibilidad sin SMOTE (sección 6) |
| Distinguir modelo histórico, configuración actual y modelo servido | "Random Forest histórico (prof. 10)" y "Random Forest config. actual (Gini, prof. 5)". Se aclara que la configuración actual **no es el artefacto servido** (otra partición) |
| Escenarios A y B | Ambos evaluados por separado, con hash, manifiesto y conteos verificados. No se tratan como pareados |
| Métricas | Se agregaron exactitud balanceada, Average Precision, MCC y Brier |
| Estadística | Tamaños reales de pliegue en la corrección de Nadeau y Bengio, IC 95 % aproximado, diferencia estandarizada, p < 0,001 en lugar de 0. **Análisis principal: los 10 pares planificados con Holm por escenario** (protocolo del administrador); el mejor contra los demás queda como complementario |
| No interpretar "no significativo" como equivalencia | Se corrigió la redacción en todos los documentos |
| K-Means con el preprocesamiento anterior | Se usa el contrato actual (sin recorte de percentiles). Se aclara cómo se escala en cada prueba de estabilidad. Se evaluaron A y B |
| Justificación de K = 4 | Se compara calidad, estabilidad, tamaño, interpretabilidad y utilidad académica (sección 7.3) |
| Resultados históricos y actuales separados | La versión 1 queda sin cambios en `resultados_evaluacion/historico_v1/` |
| Avisos de SonarCloud | Corregidos antes (sin rutas por línea de comandos, semilla en la referencia, `.to_numpy()`) |
| Refinamientos del administrador (commits `f187f69` y `069600e`) | Razón validación/entrenamiento promediada sobre los pliegues reales, Holm que conserva pares no calculables, verificación del hash de B en la carga, submuestras de K-Means con los mismos índices para todos los K, salidas nuevas siempre en `actual/<A|B>/`, lock de dependencias con hashes y 3 pruebas adicionales. Las carpetas `escenario_A/`, `escenario_B/` e `historico_v1/` quedan como evidencia versionada y no se sobrescriben |
| Integración con la corrección del administrador (commit `5ce0e52`) | El administrador integró `develop` en la rama y agregó el flujo `evaluacion-ab.yml` y `notebooks/Evaluacion_Comparativa_AB.ipynb`. Los scripts aceptan `--scenario A|B`, escriben en `resultados_evaluacion/actual/<A|B>/` con `protocolo.json`, y la referencia constante no se remuestrea con SMOTE. Se comprobó que el flujo completo, incluido su notebook, se ejecuta sin errores y da resultados idénticos a `escenario_A/` y `escenario_B/` |

## 2. Archivos del aporte

| Archivo | Para qué sirve |
|---|---|
| `evaluacion_algoritmos.py` | Comparación de clasificadores en A y B: datos verificados, pipeline por pliegue, métricas, estadística, sensibilidad sin SMOTE |
| `validacion_kmeans.py` | Validación de K-Means en A y B: métricas por K, estabilidad, perfiles |
| `Evaluacion_Comparativa_Algoritmos.ipynb` | Notebook explicado y ejecutado completo (28 celdas, 0 errores) |
| `resultados_evaluacion/` | Evidencia versionada: `escenario_A/`, `escenario_B/` (corte `1f89997`), `resumen_escenarios_A_B.csv`, `historico_v1/` y `LEEME.md`. Las ejecuciones nuevas escriben en `actual/A/` y `actual/B/` |
| `tests/test_evaluacion.py` | 9 pruebas automáticas |
| `docs/INTEGRANTE_4/INFORME_INTEGRANTE_4_EVALUACION.md` | Este informe |

## 3. Protocolo experimental

**Datos verificados** (la carga falla si no coinciden):

| Escenario | Registros | Negativos | Positivos | Lluvias incoherentes | SHA-256 lógico |
|---|---|---|---|---|---|
| A (original) | 10.000 | 5.618 | 4.382 | 4.755 | `ce6d1088db3b6ab4…` |
| B (Integrante 2) | 10.000 | 5.772 | 4.228 | 0 | `b85a0233be42d9c3…` (coincide con su manifiesto) |

**Dentro de cada escenario, todos los modelos reciben exactamente lo mismo:**

1. Separación estratificada 80/20 con `random_state=42`: 8.000 registros de entrenamiento y 2.000 de prueba.
2. `RepeatedStratifiedKFold` 5 × 3 = 15 pliegues sobre el entrenamiento, con 6.400 registros para ajustar y 1.600 para validar. Los índices se generan una sola vez y son los mismos para todos los modelos; su hash queda en `manifiesto_evaluacion.json`.
3. `Pipeline(GeoRiskPreprocessor(winsorize=False) → SMOTE → modelo)`, ajustado solo con la parte de entrenamiento de cada pliegue.
4. Solo las 9 variables del contrato. Se excluyen `id_registro`, `score_riesgo_bruto`, `indice_riesgo_deslizamiento` y la variable objetivo.
5. El mejor modelo se elige por F1-macro **solo en la validación cruzada**. La prueba final se usa una vez, para confirmar.
6. Prueba t corregida de Nadeau y Bengio, con varianza (1/15 + 1.600/6.400)·s² y 14 grados de libertad, e IC 95 % aproximado sin ajustar:
   - **Principal:** los 10 pares de modelos, fijados antes de ver los resultados, con ajuste de Holm sobre los 10 en cada escenario (`comparacion_todos_los_pares.csv`).
   - **Complementario:** el modelo con mejor media contra los otros 4, con Holm sobre 4 (`comparacion_estadistica.csv`). Es menos conservador, porque el "mejor" se elige mirando los datos.
7. A la referencia constante no se le aplica SMOTE.

**Evidencia de que no hay fuga:** `test_preprocesamiento_se_ajusta_solo_con_entrenamiento` comprueba tres cosas:
- Las medianas y el escalado aprendidos son iguales a los de un ajuste solo con entrenamiento.
- Esos parámetros difieren de los de un ajuste con todos los datos.
- Alterar los datos de evaluación no cambia lo aprendido.

Además, en el escenario A las cifras son idénticas a las de la versión 1. Eso confirma que `get_dummies`, con categorías fijas, no filtraba información en la práctica. Aun así, se corrigió para cumplir el protocolo.

## 4. Resultados del escenario A (original)

**Validación cruzada (media de 15 pliegues):**

| Modelo | F1-macro | Recall | Exactitud bal. | ROC-AUC | Avg. Precision | MCC | Brier |
|---|---|---|---|---|---|---|---|
| Referencia | 0,360 | 0,000 | 0,500 | 0,500 | 0,438 | 0,000 | 0,438 |
| Regresión logística | **0,570** | 0,551 | 0,572 | **0,604** | **0,541** | **0,142** | **0,241** |
| Árbol de decisión | 0,544 | 0,609 | 0,556 | 0,576 | 0,499 | 0,113 | 0,249 |
| RF histórico (prof. 10) | 0,556 | 0,553 | 0,558 | 0,586 | 0,522 | 0,116 | 0,244 |
| RF config. actual (Gini, prof. 5) | 0,560 | 0,579 | 0,564 | 0,596 | 0,532 | 0,127 | 0,243 |

**Prueba final (2.000 registros, 876 deslizamientos):**

| Modelo | F1-macro | Recall | MCC | Falsos negativos |
|---|---|---|---|---|
| Regresión logística | 0,579 | 0,552 | 0,158 | 392 |
| Árbol de decisión | 0,576 | 0,470 | 0,156 | 464 |
| RF histórico | 0,570 | 0,528 | 0,139 | 413 |
| RF config. actual | 0,576 | 0,563 | 0,153 | 383 |

**Comparación principal (10 pares, Holm):** todos los modelos superan a la referencia (p ajustado < 0,001). Entre los modelos reales, **ninguna diferencia es significativa**: los p ajustados van de 0,424 a 0,883.

**Complementaria** (regresión logística contra cada uno, Holm sobre 4):

| Comparado con | Diferencia F1-macro | IC 95 % | p ajustado (Holm) |
|---|---|---|---|
| Referencia | 0,211 | [0,193; 0,228] | < 0,001 |
| Árbol de decisión | 0,027 | [−0,008; 0,061] | 0,212 |
| RF histórico | 0,014 | [−0,001; 0,029] | 0,212 |
| RF config. actual | 0,010 | [−0,002; 0,023] | 0,212 |

## 5. Resultados del escenario B (lluvias coherentes)

**Validación cruzada:**

| Modelo | F1-macro | Recall | Exactitud bal. | ROC-AUC | Avg. Precision | MCC | Brier |
|---|---|---|---|---|---|---|---|
| Referencia | 0,366 | 0,000 | 0,500 | 0,500 | 0,423 | 0,000 | 0,423 |
| Regresión logística | **0,582** | 0,542 | 0,583 | **0,619** | **0,546** | **0,165** | **0,238** |
| Árbol de decisión | 0,564 | 0,571 | 0,568 | 0,592 | 0,503 | 0,135 | 0,246 |
| RF histórico (prof. 10) | 0,568 | 0,541 | 0,570 | 0,600 | 0,528 | 0,138 | 0,241 |
| RF config. actual (Gini, prof. 5) | 0,577 | 0,562 | 0,580 | 0,612 | 0,539 | 0,158 | 0,240 |

**Prueba final (2.000 registros, 846 deslizamientos):**

| Modelo | F1-macro | Recall | MCC | Falsos negativos |
|---|---|---|---|---|
| Regresión logística | 0,582 | 0,537 | 0,165 | 392 |
| Árbol de decisión | 0,567 | 0,545 | 0,136 | 385 |
| RF histórico | 0,553 | 0,516 | 0,107 | 409 |
| RF config. actual | 0,564 | 0,546 | 0,130 | 384 |

**Comparación principal (10 pares, Holm):**

| Par | Diferencia F1-macro | p sin ajustar | p ajustado (Holm, 10 pares) |
|---|---|---|---|
| Logística − Árbol | 0,018 | 0,011 | 0,064 |
| Logística − RF histórico | 0,014 | 0,028 | 0,140 |
| Árbol − RF config. actual | −0,013 | 0,065 | 0,262 |
| RF histórico − RF config. actual | −0,009 | 0,112 | 0,336 |
| Logística − RF config. actual | 0,005 | 0,389 | 0,778 |
| Árbol − RF histórico | −0,004 | 0,524 | 0,778 |

Todos los modelos superan a la referencia (p ajustado < 0,001). **Ninguna diferencia entre modelos reales es significativa** con el análisis principal.

**Complementaria** (regresión logística contra cada uno, Holm sobre 4):

| Comparado con | Diferencia F1-macro | IC 95 % | p ajustado (Holm) |
|---|---|---|---|
| Referencia | 0,216 | [0,204; 0,229] | < 0,001 |
| Árbol de decisión | 0,018 | [0,005; 0,032] | 0,032 |
| RF histórico | 0,014 | [0,002; 0,027] | 0,056 |
| RF config. actual | 0,005 | [−0,007; 0,017] | 0,389 |

Gráficos de cada escenario: `grafico_1_metricas_principales.png`, `grafico_2_dispersion_pliegues.png` y `grafico_3_matrices_confusion.png`.

## 6. Sensibilidad del protocolo: sin SMOTE

| Modelo | F1-macro A (con / sin SMOTE) | Recall A (con / sin) | F1-macro B (con / sin) | Recall B (con / sin) |
|---|---|---|---|---|
| Regresión logística | **0,570** / 0,540 | 0,551 / 0,306 | **0,582** / 0,551 | 0,542 / 0,289 |
| Árbol de decisión | 0,544 / 0,536 | 0,609 / 0,315 | 0,564 / 0,531 | 0,571 / 0,267 |
| RF histórico | 0,556 / 0,565 | 0,553 / 0,487 | 0,568 / 0,568 | 0,541 / 0,473 |
| RF config. actual | 0,560 / **0,573** | 0,579 / 0,533 | 0,577 / **0,579** | 0,562 / 0,534 |

Sin SMOTE, el mejor por F1-macro pasa a ser el **Random Forest con la configuración actual**, en ambos escenarios. La regresión logística y el árbol pierden casi la mitad del recall, porque no tienen ponderación de clases. El Random Forest ya se balancea con `class_weight="balanced"` y con SMOTE queda balanceado dos veces. **Conclusión:** el ganador depende del protocolo. SMOTE para todos es un protocolo común válido, pero favorece a los modelos sin ponderación.

## 7. Validación de K-Means

**Protocolo:** contrato actual de `kmeans_service._prepare` (desde el PR #5): seis variables, valores fuera de rango reemplazados por la mediana, sin recorte de percentiles. Luego se estandariza.
- **Semillas:** 10, con la transformación fija.
- **Submuestras:** 20 del 80 %, **reajustando el escalado** en cada una y asignando después los 10.000 registros.
- **Estabilidad:** se mide con el índice de Rand ajustado (ARI).
- **Etiqueta:** no participa en el ajuste; se usa solo para describir.

### 7.1 Métricas por K

| K | Silhouette A | Silhouette B | Davies-Bouldin A | Davies-Bouldin B | Calinski-H. A | Calinski-H. B | ARI submuestras A | ARI submuestras B |
|---|---|---|---|---|---|---|---|---|
| 2 | **0,236** | 0,229 | 1,804 | 1,906 | 1.439 | 2.044 | 0,349 ± 0,485 | 0,973 ± 0,015 |
| 3 | 0,155 | **0,250** | 2,020 | 1,554 | 1.532 | 2.053 | 0,928 ± 0,168 | 0,918 ± 0,217 |
| **4** | 0,165 | 0,181 | 1,782 | 1,608 | 1.538 | **2.068** | 0,833 ± 0,172 | **0,978 ± 0,019** |
| 5 | 0,174 | 0,166 | 1,588 | 1,516 | **1.605** | 1.931 | **0,974 ± 0,008** | 0,746 ± 0,110 |
| 6 | 0,158 | 0,167 | 1,498 | **1,449** | 1.564 | 1.844 | 0,758 ± 0,181 | 0,824 ± 0,153 |

Las columnas de ARI en submuestras son la evidencia versionada (corte `1f89997`, submuestras independientes por K). Con el código actual, que usa las **mismas 20 submuestras para todos los K**, la estabilidad cambia levemente. Las métricas por K, las semillas y los perfiles no cambian:

| K | ARI actual A | ARI actual B |
|---|---|---|
| 2 | 0,349 ± 0,485 | 0,973 ± 0,015 |
| 3 | 0,944 ± 0,091 | 0,950 ± 0,157 |
| **4** | 0,866 ± 0,160 | **0,978 ± 0,008** |
| 5 | **0,977 ± 0,004** | 0,773 ± 0,134 |
| 6 | 0,777 ± 0,170 | 0,773 ± 0,183 |

Las conclusiones se mantienen: en A el más estable es K = 5, y en B lo es K = 4. Ambas versiones son reproducibles con su código respectivo.

Davies-Bouldin en A sigue mejorando hasta K = 7 (1,417). Con K = 4, el ARI frente a las semillas es ≥ 0,984 en A y ≥ 0,989 en B. El grupo más pequeño tiene el 12,2 % de los registros en A y el 9,6 % en B.

### 7.2 Perfiles con K = 4 (descriptivo)

| Grupo | Lluvia 7 días A / B (mm) | Deslizamientos A | Deslizamientos B |
|---|---|---|---|
| Saturación por lluvia acumulada | 659 / 723 | **57,9 %** | **64,2 %** |
| Lluvia reciente de alta intensidad | 131 / 222 | 42,8 % | 43,0 % |
| Altiplano de gran elevación | 108 / 155 | 42,4 % | 39,6 % |
| Valles de menor elevación | 105 / 158 | 40,9 % | 39,0 % |
| Tasa general | — | 43,8 % | 42,3 % |

Asociación grupo–deslizamiento:
- **A:** chi-cuadrado = 120,35 (gl = 3, p < 0,001), V de Cramér = 0,110.
- **B:** chi-cuadrado = 217,67 (gl = 3, p < 0,001), V de Cramér = 0,148.

Es una asociación débil dentro de datos sintéticos, y no implica causalidad ni validación de campo. La pendiente (29,8°–30,9°) y la humedad (59,4 %–60,5 %) casi no cambian entre grupos, así que los nombres de los perfiles corresponden a lo que realmente los separa: la lluvia acumulada y la elevación.

### 7.3 Justificación de K = 4

- **Calidad:** la estructura es débil en ambos escenarios (Silhouette < 0,25). K = 4 no es el mejor por todas las métricas: en A, Silhouette prefiere 2 y Calinski-Harabasz prefiere 5.
- **Estabilidad:** en la tabla actual de submuestras comunes, el ARI medio para K = 4 fue 0,866 en A y 0,978 en B. El resultado histórico de A (0,833) usó otras submuestras y no sustituye la cifra actual. K = 2 en A es muy inestable, así que elegir solo por Silhouette sería un error.
- **Tamaño:** ningún grupo queda por debajo del 9 %.
- **Interpretabilidad y utilidad académica:** son cuatro perfiles comunicables y coherentes con sus nombres, como los del H4.
- **Criterio:** K = 4 se conserva por interpretabilidad y utilidad académica, respaldado por su estabilidad. En el escenario B, además, es el mejor por Calinski-Harabasz y el más estable. No se modifica el K del sistema; esa decisión corresponde al administrador.

## 8. Justificación del mejor algoritmo

- Todos los modelos reales superan a la referencia (p ajustado < 0,001 en A y B).
- Con el protocolo común, la **regresión logística** tiene el mejor F1-macro, ROC-AUC, MCC y Brier medios en ambos escenarios.
- Con el análisis principal (10 pares, Holm), **ninguna diferencia entre modelos reales es significativa en A ni en B**. La más cercana es logística contra árbol en B (p sin ajustar 0,011; ajustado 0,064). Solo en el análisis complementario, de 4 comparaciones, queda por debajo de 0,05 (p = 0,032). La conclusión se basa en el principal.
- Frente al Random Forest actual, la diferencia es pequeña y no significativa en ambos escenarios. Además, se invierte sin SMOTE. **Esto no demuestra que sean equivalentes:** los intervalos muestran el rango plausible de la diferencia.
- El árbol de decisión es el menos confiable: en A, su recall en validación cruzada es 0,609 ± 0,105, y cae a 0,470 en la prueba.
- Mantener el Random Forest en la API es razonable. Para detectar más deslizamientos, la palanca es el umbral de decisión (tarea del Integrante 1).

## 9. Pruebas y reproducibilidad

| Verificación | Resultado |
|---|---|
| `python -m pytest -q` (estado actual de la rama, commit `2fe6b82`) | 57 pruebas pasan (10 de este aporte y 47 del proyecto) |
| Flujo `evaluacion-ab.yml` del administrador (scripts y su notebook con nbconvert) | Se ejecuta completo, sin errores. Las tablas de clasificadores, métricas por K, semillas y perfiles son idénticas a `escenario_A/` y `escenario_B/`; solo cambia la estabilidad por submuestras (sección 7.1) |
| `Evaluacion_Comparativa_Algoritmos.ipynb` con el código actual | Se ejecuta sin errores. Sus salidas guardadas son del corte `1f89997` |
| `python -m pip check` | Sin dependencias rotas |
| `git diff --check` | Sin errores |
| `python evaluacion_algoritmos.py --verificar` | A y B reproducibles (dos ejecuciones idénticas) |
| Notebook (Restart & Run All) | 28 celdas, 0 errores; sus CSV son idénticos byte a byte a los de los scripts |
| Entorno | Python 3.11.18, scikit-learn 1.3.2, imbalanced-learn 0.11.0, pandas 2.1.4, numpy 1.26.2, matplotlib 3.8.2 |

Las 9 pruebas cubren:
- La exclusión de variables prohibidas.
- El ajuste solo con entrenamiento.
- Los pliegues compartidos y la validez de las métricas.
- La reproducibilidad.
- La fórmula de la prueba t y su intervalo.
- El ajuste de Holm y el formato de los p-valores.
- La compatibilidad con el escenario B.
- Las métricas de K-Means por K.
- La estabilidad de K-Means y su independencia de la variable objetivo.

Para reproducir:

```bash
python Dataset_10000_Bolivia_Sintetico.py
python Dataset_10000_Bolivia_Sintetico_B.py
python evaluacion_algoritmos.py --verificar
python validacion_kmeans.py
```

## 10. Limitaciones

- **Datos sintéticos:** la etiqueta se sortea con azar, por eso ningún modelo supera un ROC-AUC de 0,62.
- **Pruebas estadísticas:** la corrección de Nadeau y Bengio es aproximada, porque los pliegues no son independientes. Los p-valores solo valen dentro de este protocolo y estos datos simulados.
- **A y B:** son simulaciones distintas, no pareadas, y sus diferencias no prueban causalidad.
- **Protocolo distinto del modelo servido:** este análisis usa una separación estratificada 80/20; `train_model.py` usa `StratifiedGroupKFold`. Estas cifras no son las del modelo de la API.
- **Hiperparámetros:** si el Integrante 1 los cambia, basta con volver a ejecutar los scripts.

## 11. Commits y Pull Request

Commits de la rama `feat/comparacion-algoritmos`, todos desde la cuenta personal:

| Commit | Contenido |
|---|---|
| `3af67e1` feat(evaluacion): agregar modulo de evaluacion | Versión inicial |
| `775ae6d` feat(evaluacion): actualizar comparacion y validar k-means | K-Means y resultados v1 |
| `9a9090f` test(evaluacion): agregar pruebas de comparacion y k-means | Pruebas v1 |
| `9c34006` docs(evaluacion): agregar informe del integrante 4 | Informe v1 |
| `762c707` Add files via upload | Corrección de SonarCloud (sin rutas por línea de comandos, semilla, `.to_numpy()`) |
| `32b260f` chore(evaluacion): reorganizar resultados por escenario | Se retiran los resultados v1 de la raíz de la carpeta (quedan en `historico_v1/`) |
| `5ce0e52` fix(evaluacion): integrar develop y corregir protocolo A/B (administrador) | Merge de `develop`, flujo `evaluacion-ab.yml` y notebook A/B (aporte del administrador) |
| `e96a590` fix(evaluacion): ajustar preprocesamiento dentro de cada fold y evaluar escenarios a y b | Scripts, notebook y resultados v2 |
| `fd7d9b4` test(evaluacion): ampliar pruebas de fuga, estadistica y escenario b | Pruebas v2 |
| `f187f69` fix(evaluacion): corregir evidencia reproducible A/B y dependencias (administrador) | Lock de dependencias, ajustes del flujo y del notebook A/B |
| `1f89997` fix(evaluacion): compatibilizar con el flujo a/b y comparar los 10 pares | `--scenario`, `actual/<A|B>`, `protocolo.json`, sin SMOTE en la referencia, tabla de 10 pares, notebook |
| `31e7b60`, `8623c49` feat(evaluacion): agregar comparacion de los 10 pares | Tablas de 10 pares en `escenario_A/` y `escenario_B/` |
| `069600e` fix(evaluacion): reconciliar el workflow con los protocolos A/B (administrador) | Refinamientos de la sección 1 |
| `dbdef35` y `2fe6b82` | Informe movido a `docs/INTEGRANTE_4/` y retirado el anterior |
| docs(evaluacion): actualizar informe del integrante 4 (v2.2) | Este informe |

**Comentario para el PR #7:**

> **Correcciones de la auditoría:**
> - Rama actualizada con `develop` (PR #5 y #6).
> - El preprocesamiento (`GeoRiskPreprocessor`) y SMOTE se ajustan dentro de cada pliegue, sin `get_dummies` previo.
> - Se evalúan por separado los escenarios A (5.618/4.382, 4.755 incoherencias) y B (5.772/4.228, 0 incoherencias, hash del manifiesto verificado).
> - Nuevas métricas: exactitud balanceada, Average Precision, MCC y Brier.
> - Estadística: Nadeau y Bengio con tamaños reales de pliegue, IC 95 % y Holm.
> - Sensibilidad sin SMOTE.
> - K-Means con el contrato actual en A y B, con el escalado reajustado en las submuestras.
> - Justificación de K = 4 por criterios.
> - La versión 1 se conserva en `historico_v1/`.
>
> **Compatibilidad con el commit del administrador (`5ce0e52`):** los scripts aceptan `--scenario A|B` y escriben en `resultados_evaluacion/actual/<A|B>/` con `protocolo.json`. El flujo `evaluacion-ab.yml` y `notebooks/Evaluacion_Comparativa_AB.ipynb` se ejecutan completos. La referencia no se remuestrea, y se agrega la comparación de los 10 pares con Holm por escenario.
>
> **Resultados:** con el protocolo común, la regresión logística tiene el mejor F1-macro medio (A 0,570; B 0,582), pero con los 10 pares y Holm ninguna diferencia entre modelos reales es significativa (la más cercana: logística − árbol en B, p ajustado 0,064). Sin SMOTE, el Random Forest pasa a ser el mejor. K = 4 es el más estable y el mejor por Calinski-Harabasz en B.
>
> **Evidencia:** `pytest` → 57 pruebas pasan; flujo A/B ejecutado sin errores; notebook ejecutado completo; `--verificar` reproducible en A y B. Los refinamientos del administrador (`f187f69`, `069600e`) solo cambian levemente la estabilidad de K-Means por submuestras, sin alterar las conclusiones.

## Entorno de ejecución actual

El workflow ejecuta el notebook con NBClient sobre Python 3.11 y conserva el notebook de origen sin cambios. La versión de scikit-learn del nuevo lock es 1.5.2. Los CSV y las salidas guardadas en commits anteriores conservan sus versiones originales; una regeneración moderna debe identificar su lock y no sustituir las cifras históricas. Los resultados previos se reproducen con su entorno y commit de referencia, solo en un entorno aislado.
