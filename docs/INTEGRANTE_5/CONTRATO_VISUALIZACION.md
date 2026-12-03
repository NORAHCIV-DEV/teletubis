# Integrante 5 — Visualización y Data Storytelling

## Alcance

La página **Resultados** presenta indicadores del Random Forest que sirve la API, la matriz de confusión, las bandas de riesgo y un resumen descriptivo por departamento. No compara candidatos experimentales del Integrante 1 ni presenta K-Means como clasificador. Los departamentos se muestran como frecuencias del conjunto sintético, no como estimaciones del riesgo territorial real.

## Contrato de `GET /resultados`

Cuando la aplicación carga el bundle con manifiesto, el endpoint usa el modelo, transformador, columnas, métricas y partición ya cargados por la API. Resuelve el archivo de dataset declarado por el escenario, verifica sus hashes físico y lógico, prepara las filas con las reglas deterministas del preprocesamiento y selecciona únicamente `evaluation_ids` de `particion_evaluacion.json`. El transformador serializado aplica `transform`; la consulta no ajusta imputadores, codificadores ni escaladores y no entrena el modelo.

El endpoint vuelve a calcular métricas, bandas y matriz de confusión, y compara las métricas reproducibles con `metricas_evaluacion.json`. Un dataset ausente, un hash distinto, IDs no encontrados o métricas no reproducibles generan HTTP 503. Las bandas usan los cortes de `POST /predecir`: Bajo < 25 %, Moderado < 50 %, Alto < 75 % y Muy Alto ≥ 75 %. Una banda sin registros conserva `tasa_evento_pct: null`.

La caché se limita a una respuesta por combinación de `artifact_set_id`, hash del dataset y ruta. Los errores no se almacenan. La API carga el bundle al iniciar; para aplicar otro entrenamiento se deben instalar juntos sus artefactos y reiniciar FastAPI.

## Compatibilidad y transición

Mientras `develop` mantenga el contrato anterior, `/resultados` puede mostrar una referencia histórica calculada con el mismo holdout 80/20 que usa `/info`; la respuesta lleva `verificado: false` y declara esa partición como legado. Si el directorio ya contiene manifiesto, métricas o partición nuevos pero la API no cargó el bundle validado, responde 503 y no reconstruye el holdout antiguo.

El contrato del PR #5 ya está integrado en `develop`. `create_app` registra `register_results_endpoint` después de declarar los endpoints de la API y usa el bundle que el ciclo de vida carga en `application.state.bundle`. El directorio del dataset se configura con `dataset_dir` o `GEORISK_DATASET_DIR`. En esta ruta, `/resultados` utiliza los IDs de evaluación guardados y devuelve `verificado: true`.

## Interpretación y límites

- Accuracy, precisión, recall, F1 binario y F1 macro describen la misma partición guardada.
- La matriz de confusión usa el orden `[sin evento, evento]` y se deriva de las predicciones reproducidas.
- Las tasas por banda y departamento describen la etiqueta sintética observada en la evaluación; no prueban calibración ni incidencia real.
- El recuadro de lectura operativa resalta los falsos negativos para orientar la revisión de alertas, no para recomendar una evacuación automática.
- La pantalla distingue resultados verificados de referencias históricas y muestra una nota de alcance junto a los indicadores.

## Presentaciones

`GeoRisk_AI_Data_Storytelling.pptx` conserva el 83,35 % únicamente como referencia histórica del árbol en el escenario A y el protocolo anterior. La diapositiva identifica la cifra como no reproducida y no vigente; no la sustituye por una métrica de Random Forest.

`GeoRisk_AI_Presentacion_Final.pptx` identifica las cifras anteriores como escenario A/protocolo histórico, diferencia los clasificadores del agrupamiento K-Means y deja pendiente la actualización de métricas hasta integrar la evaluación del equipo. La prueba visual se realizó exportando las diapositivas modificadas a PDF e inspeccionando las páginas actualizadas.

La interfaz React compila y pasa lint salvo una advertencia preexistente en `Configuracion.jsx:73`. No se completó la navegación visual en Chromium: el ejecutable local apunta a un binario ausente y la descarga de Playwright fue rechazada con HTTP 403.

## Estado de publicación

El PR #5 se integró en `develop` mediante el commit `0fd6a891da95c7b593ba7829001e83165ce7e56b`. El PR #6 se fusionó en `develop` mediante el commit `2655899298648fe9b76f37bd40716de6b6bc2913`, desde la rama `feat/visualizacion-resultados` en el SHA `cd37f1371bea7546815ff9c91dcef1dbccc3f6f9`. Después se ajustó el disparador de CI en `develop`, preservando la instalación `--only-binary=:all:`; el SHA actual al registrar esta nota es `028f4193d463e0c2211782a6b02197cdb2d362ec`. La cuenta que figura como autora en GitHub es `ejuanangel31-coder`.

El administrador `NORAHCIV-DEV` fue solicitado como revisor del PR #6. La contribución del Integrante 5 queda limitada a visualización, el endpoint, documentación y la conexión necesaria en la API.

## Registro de verificación — 3 de diciembre de 2026

- En un clon limpio de `feat/visualizacion-resultados`, `git diff --check origin/develop...HEAD` no reportó errores.
- `python -m pip check` terminó con `No broken requirements found`.
- `python -m pytest -q` en la rama individual aprobó 9 pruebas. Se registró una advertencia de `joblib/loky` por no poder detectar los núcleos físicos del entorno.
- `npm ci`, `npm run lint` y `npm run build` terminaron correctamente. Lint conserva el aviso de `Configuracion.jsx:73`; la compilación generó un bundle de 696,50 kB y mostró el aviso de tamaño de Vite.
- En la rama integrada localmente, `python -m pytest -q` aprobó 40 pruebas. La prueba HTTP confirmó que `/info` y `/resultados` reportan el mismo `artifact_set_id`, partición, hash del dataset y métricas a la precisión pública de `/info`.
- La prueba de navegación visual de la aplicación en Chromium sigue pendiente: en la ejecución anterior Playwright no encontró su binario y la descarga del navegador fue rechazada con HTTP 403. No se reporta una prueba visual de la interfaz como completada.
- SonarCloud aprobó el SHA anterior `7ff1dbb06aa9b2802eac82724019a4d5d6a89d43`. Los runs #24–#26 no iniciaron jobs porque el comando `--only-binary=:all:` estaba en una línea YAML sin bloque ni comillas. Se corrigió usando un bloque de ejecución, conservando el control de paquetes precompilados. El run #27, sobre el SHA `028f4193d463e0c2211782a6b02197cdb2d362ec`, terminó correctamente: `pruebas-python` y `build-frontend` aprobados.

## Estado final

La integración con el preprocesamiento, el PR #6 y el CI quedaron completados en `develop`. El endpoint usa el bundle verificado de escenario B; las 40 pruebas locales y ambos jobs de GitHub Actions terminaron correctamente. La revisión visual interactiva de la interfaz en Chromium no se ejecutó porque el navegador no estuvo disponible en el entorno; la compilación frontend y las pruebas API sí pasaron.

Las pruebas HTTP necesitan `httpx`; `requirements-test.txt` incluye esa dependencia y CI instala el manifiesto de pruebas junto con `pytest`. El PR #5 también modifica estos archivos de CI/dependencias, por lo que deben conciliarse al actualizar `develop`.
