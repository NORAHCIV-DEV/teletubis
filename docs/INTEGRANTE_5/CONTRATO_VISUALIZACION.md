# Integrante 5 — Visualización y Data Storytelling

## Alcance

La página **Resultados** presenta indicadores del Random Forest que sirve la API, la matriz de confusión, las bandas de riesgo y un resumen descriptivo por departamento. No compara candidatos experimentales del Integrante 1 ni presenta K-Means como clasificador. Los departamentos se muestran como frecuencias del conjunto sintético, no como estimaciones del riesgo territorial real.

## Contrato de `GET /resultados`

Cuando la aplicación carga el bundle con manifiesto, el endpoint usa el modelo, transformador, columnas, métricas y partición ya cargados por la API. Resuelve el archivo de dataset declarado por el escenario, verifica sus hashes físico y lógico, prepara las filas con las reglas deterministas del preprocesamiento y selecciona únicamente `evaluation_ids` de `particion_evaluacion.json`. El transformador serializado aplica `transform`; la consulta no ajusta imputadores, codificadores ni escaladores y no entrena el modelo.

El endpoint vuelve a calcular métricas, bandas y matriz de confusión, y compara las métricas reproducibles con `metricas_evaluacion.json`. Un dataset ausente, un hash distinto, IDs no encontrados o métricas no reproducibles generan HTTP 503. Las bandas usan los cortes de `POST /predecir`: Bajo < 25 %, Moderado < 50 %, Alto < 75 % y Muy Alto ≥ 75 %. Una banda sin registros conserva `tasa_evento_pct: null`.

La caché se limita a una respuesta por combinación de `artifact_set_id`, hash del dataset y ruta. Los errores no se almacenan. La API carga el bundle al iniciar; para aplicar otro entrenamiento se deben instalar juntos sus artefactos y reiniciar FastAPI.

## Compatibilidad y transición

Mientras `develop` mantenga el contrato anterior, `/resultados` puede mostrar una referencia histórica calculada con el mismo holdout 80/20 que usa `/info`; la respuesta lleva `verificado: false` y declara esa partición como legado. Si el directorio ya contiene manifiesto, métricas o partición nuevos pero la API no cargó el bundle validado, responde 503 y no reconstruye el holdout antiguo.

Con el contrato del PR #5, se debe registrar `register_results_endpoint` dentro de `create_app` después de configurar el ciclo de vida que carga `application.state.bundle`, usando el directorio del dataset del manifiesto. En esta ruta de bundle el resultado lleva `verificado: true`. El PR #5 continúa siendo una dependencia de integración: sus commits no se incorporan a esta contribución individual.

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

La rama de trabajo propuesta es `feat/visualizacion-resultados`, con base en `develop`. El PR #5 de preprocesamiento sigue abierto; la integración que consume su bundle debe verificarse una vez que el administrador integre ese contrato. Los resultados de pruebas, commits y estado de GitHub Actions se registrarán en la descripción del PR cuando la publicación esté habilitada.

Las pruebas HTTP necesitan `httpx`; `requirements-test.txt` incluye esa dependencia y CI instala el manifiesto de pruebas junto con `pytest`. El PR #5 también modifica estos archivos de CI/dependencias, por lo que deben conciliarse al actualizar `develop`.
