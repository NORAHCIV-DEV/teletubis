# Migración y contrato de artefactos de Integrante 2

## Regenerar desde una instalación limpia

Usa Python 3.11 y las dependencias del repositorio:

```powershell
python -m pip install -r requirements-test.txt
python Dataset_10000_Bolivia_Sintetico_B.py
python preprocesamiento_datos.py --scenario B
python train_model.py --scenario B
python train_kmeans.py --scenario B
```

Para reproducir el escenario A, selecciónalo explícitamente en los tres comandos:

```powershell
python preprocesamiento_datos.py --scenario A
python train_model.py --scenario A
python train_kmeans.py --scenario A
```

Si B no existe, el entrenamiento se detiene y muestra el comando para generarlo. No se selecciona A como reemplazo. También puedes pasar `--dataset`, `--input` o `--output-dir` según el script.

## Migrar artefactos anteriores

La API ya no combina modelos y transformadores de ejecuciones distintas. Si faltan archivos o el manifiesto usa un esquema anterior, elimina o mueve los artefactos generados locales y vuelve a ejecutar la secuencia de B anterior. Después reinicia el proceso de FastAPI para que cargue el bundle completo. El servicio comprueba el bundle al iniciar y no usa silenciosamente archivos antiguos.

El bundle de Random Forest debe contener:

- `modelo_deslizamientos.joblib`, `preprocesador_deslizamientos.joblib`, `scaler.joblib` y `columnas_modelo.joblib`.
- `metricas_evaluacion.json`, `particion_evaluacion.json` y `manifiesto_entrenamiento.json`.

El manifiesto de esquema 2 enlaza los artefactos con hashes SHA-256, orden de predictores, escenario, dataset físico y firma lógica, métricas, IDs de partición y `artifact_set_id`. La aplicación valida esas relaciones antes de servir `/predecir` y `/info`. Los artefactos K-Means viven en `artifacts/` y se validan al cargarse; si faltan, `/segmentacion` responde 503.

## Interfaz para Integrante 1

- Generador: `Dataset_10000_Bolivia_Sintetico_B.py`.
- Dataset: `Dataset_10000_Bolivia_Sintetico_B.csv` (generado localmente e ignorado por Git).
- Manifiesto: `manifest_scenario_b.json`, generado junto al CSV.
- Reproducción: `python Dataset_10000_Bolivia_Sintetico_B.py` (semilla por defecto 42, 10.000 filas).
- Esquema: el manifiesto contiene el orden exacto de todas las columnas; los predictores del clasificador son precipitación 24h/3d/7d, pendiente, elevación, humedad, departamento, tipo de suelo y geología. La etiqueta es `deslizamiento_ocurrido`.
- Evidencia conservada del generador: semilla 42, 10.000 filas, etiquetas 0/1: 5.772/4.228, cero acumulaciones de lluvia incoherentes y SHA físico histórico `7cd2529e65571a0b6138639fe2f9bdf3a4101ee3353eb2a177e06d7fa8e28cc7`. El manifiesto registra el commit del generador (`generator_git_commit`), el hash físico y la firma lógica.

El SHA físico identifica bytes y puede cambiar por saltos de línea. La firma lógica normaliza CRLF/CR a LF antes de calcular el hash; sirve para comparar el contenido CSV entre Windows y Linux. Los resultados históricos no se reescriben.

## Interfaz para Integrante 5 y otros consumidores

`particion_evaluacion.json` es la única fuente de IDs de train y evaluación para ese bundle. `metricas_evaluacion.json` contiene las métricas calculadas con esa partición. El `artifact_set_id` y los hashes permiten comprobar que métricas, modelo y partición pertenecen al mismo entrenamiento. Un endpoint de resultados no debe recrear un holdout distinto ni inferir las métricas desde un CSV actual. La respuesta de `/info` conserva `modelo`, `n_estimators`, `accuracy`, `f1_macro`, `version`, `dataset_size` y `evaluado_en`, además de escenario, hashes y partición.

El frontend puede seguir usando `/predecir`, `/info` y `/segmentacion`. La ruta `/resultados` pertenece a otro componente y no se implementa aquí.

## Límite conocido de SMOTE

El entrenamiento conserva la estrategia aprobada y sus hiperparámetros. SMOTE se ejecuta después de One-Hot Encoding, por lo que puede crear valores fraccionarios en columnas dummy. El bosque puede entrenar con esos vectores, pero esos puntos sintéticos no representan una categoría real. No se afirma que esta limitación haya sido resuelta; cambiar a SMOTENC u otra metodología requiere una decisión coordinada.
