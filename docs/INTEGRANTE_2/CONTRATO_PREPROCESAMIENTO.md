# Contrato de preprocesamiento e inferencia

## Datos de entrenamiento

`validate_and_clean_dataset` ejecuta reglas deterministas: columnas requeridas, conversión numérica, rangos físicos básicos, etiquetas exactas 0/1, IDs y duplicados, categorías y reporte. No aprende medianas ni cuantiles. Los valores numéricos inválidos pasan a faltante para imputación posterior; ninguna etiqueta se imputa.

## Ajuste y aplicación

`GeoRiskPreprocessor.fit(X_train)` aprende medianas numéricas, modas categóricas, One-Hot Encoder con vocabulario aprobado y `StandardScaler`. La winsorización es configurable y por defecto está desactivada. Si se activa, sus límites 1%-99% se calculan solo con train. `transform(X_eval)` y las solicitudes API usan el mismo estado serializado y el orden de columnas guardado; no recalculan estadísticas.

La categoría desconocida en datos de entrenamiento se contabiliza y se trata como faltante; en inferencia una categoría no reconocida produce HTTP 422. Categorías aceptadas: departamentos La Paz, Cochabamba, Chuquisaca, Tarija, Oruro y Potosi; suelo Arenoso, Arcilloso, Franco y Limoso; geología Sedimentaria, Metamórfica e Ígnea. Se normalizan mayúsculas, acentos, espacios y alias declarados.

## Partición y Random Forest

- Validación determinista y control de grupos equivalentes preceden al split.
- `StratifiedGroupKFold(5, shuffle=True, random_state=42)` define la partición reproducible guardada en `particion_evaluacion.json`.
- Imputación, codificación, límites configurables y escalado se ajustan con train.
- SMOTE se aplica solo al train ya transformado.
- Random Forest conserva 100 árboles, Gini, profundidad 5, `min_samples_split=10`, semilla 42 y pesos balanceados.
- El holdout se transforma sin `fit` y se usa solo para reportar métricas. La sensibilidad con y sin winsorización no selecciona el modelo servido.

## Artefactos y API

`train_model.py` crea el modelo, `preprocesador_deslizamientos.joblib`, scaler, columnas, métricas, partición y manifiesto con hashes/versiones. `app.py` carga estos artefactos desde `GEORISK_ARTIFACT_DIR` (por defecto raíz del repositorio). `POST /predecir` requiere acumulaciones coherentes; `/info` muestra las métricas del manifiesto asociado; `/segmentacion` conserva los metadatos de K-Means. K-Means usa solo sus seis predictores numéricos y no necesita la variable objetivo.

No existe `GET /resultados` en el commit evaluado. El integrante responsable debe integrarlo con el mismo manifiesto de evaluación/artefactos, sin reconstruir el holdout a partir de una semilla solamente. La compatibilidad con ese futuro endpoint queda pendiente de coordinación con el equipo.
