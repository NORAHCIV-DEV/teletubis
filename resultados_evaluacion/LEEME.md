# Resultados del Integrante 4

| Carpeta / archivo | Contenido |
|---|---|
| `escenario_A/` | Dataset original (4.755 registros con lluvias incoherentes). Comparación de clasificadores, sensibilidad sin SMOTE, validación de K-Means y `manifiesto_evaluacion.json` (hashes, partición, versiones) |
| `escenario_B/` | Dataset con lluvias coherentes del Integrante 2 (0 incoherencias). Mismo contenido que A |
| `resumen_escenarios_A_B.csv` | Tabla descriptiva A y B. No es una comparación pareada ni causal |
| `historico_v1/` | Primera versión del aporte (solo escenario A, preprocesamiento anterior). Se conserva sin cambios como evidencia histórica |

Las carpetas versionadas preservan la evidencia del aporte. Los scripts actuales escriben por separado en `actual/A/` y `actual/B/`; no sustituyen los archivos anteriores. Consulta la [guía de reproducción](../docs/ENTREGA_FINAL/README.md#reproducir-la-evaluación-ab) para instalar el lock de Python 3.11 y ejecutar el notebook actualizado.
