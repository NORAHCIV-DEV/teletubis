# GeoRisk AI: informe de validación posterior al PR #11

UNIFRANZ · Minería de Datos · 3 de diciembre de 2026

## Estado inicial comprobado

El [PR #11](https://github.com/NORAHCIV-DEV/teletubis/pull/11) integró los PR #7, #9 y #10. El remoto estaba en `main=7cae5a746629f03776acdb96f0d8f1f773957f4c` y `develop=61a80c30b777a02a48caf33fdb2ba53f740e693b`, divergencia 1/0 y árbol de archivos idéntico. No se registró una aprobación formal en el PR #11.

## Causa exacta y corrección propuesta

[SonarCloud en main](https://sonarcloud.io/dashboard?id=NORAHCIV-DEV_teletubis): fallo de seguridad de código nuevo **C** (3) frente a **A** (1). Fiabilidad y mantenibilidad A, duplicación nueva 1,8 % (máximo 3 %) y hotspots revisados 100 %. Cobertura no figuraba como condición fallida. No se cambiaron el Quality Gate, sus reglas ni exclusiones.

| Archivo y línea previos | Regla | Severidad | Causa y corrección | Verificación |
|---|---|---|---|---|
| `train_model.py:85`, `:102` | `pythonsecurity:S8707` | Alta en impacto de seguridad; Major en API de incidencias | Una ruta libre en `--output-dir` alcanzaba la creación y lectura de archivos. La CLI ahora selecciona destinos fijos `.` o `artifacts` dentro del proyecto y rechaza enlaces en destinos; limita el CSV y el manifiesto al proyecto. Se conserva la API Python para llamadores de confianza. | Pruebas de destinos admitidos, rutas externas, CSV inválido y enlaces; entrenamiento B real. |
| `.github/workflows/ci.yml:36` | `githubactions:S6505` | Media en impacto de seguridad; Major en API de incidencias | `npm ci` permitía ejecutar scripts de instalación. Se usa `--ignore-scripts`, como en el Dockerfile frontend. | Instalación limpia, lint, build y npm audit. |
| `app.py:209` | `python:S9152` | Major | Una excepción al salir del contexto podía omitir la limpieza de los artefactos. Se usa `finally`. | Prueba que fuerza una excepción y comprueba la limpieza del estado. |

Se amplía el disparador de `demo-smoke` para que cambios en `app.py` o `train_model.py` vuelvan a comprobar el contenedor. No se modificaron modelos servidos, hiperparámetros ni experimentos históricos.

## Evidencia del candidato integrado por el PR #11

- [CI de main](https://github.com/NORAHCIV-DEV/teletubis/actions/runs/47213705276): 63 pruebas Python y compilación aprobadas en `7cae5a7`.
- [Docker, API y Chromium](https://github.com/NORAHCIV-DEV/teletubis/actions/runs/47213506233): aprobados en `61a80c3`; se verificaron 9 PNG del artefacto en escritorio y móvil. Las 30 combinaciones en 5 resoluciones corresponden a la auditoría previa, no a este run.
- [Evaluación A/B](https://github.com/NORAHCIV-DEV/teletubis/actions/runs/47213506198): aprobada y artefacto verificado; notebook 3/3 celdas sin error. A: 10.000 filas, 4.755 incoherencias. B: 10.000 filas, cero incoherencias, hash portátil `b85a0233be42d9c3ffd5b67a531f6152b5c003973863685e5a06beee076dcc46`.
- [Random Forest A/B complementario](https://github.com/NORAHCIV-DEV/teletubis/actions/runs/47213506210): aprobado; evidencia distinta del modelo servido y de los commits experimentales originales. Datos sintéticos, sin validez como alerta operativa.

## Verificación del parche y pendientes de entrega

- Python 3.11.18, instalación desde el lock con hashes, `pip check` sin incompatibilidades y **70 pruebas aprobadas** (7 casos adicionales). Cobertura local medida con ramas, combinando `app.py` (74 %) y `train_model.py` (84 %): **78 %**. No es cobertura global ni una métrica importada por SonarCloud.
- `npm ci --ignore-scripts`, lint y build aprobados. `npm audit`: 0 vulnerabilidades reportadas. Se mantienen los avisos no bloqueantes ya conocidos.
- Reentrenamiento B mediante la CLI: Random Forest accuracy 0,6015, F1 macro 0,5935 y 378 falsos negativos; K-Means k=4 con silueta 0,1817. API: `/health`, `/info`, `/resultados`, `/segmentacion`, `/docs` y predicción válida, HTTP 200; predicción inválida, HTTP 422.

- El Quality Gate del candidato de corrección se debe verificar en GitHub sobre el SHA publicado y, tras la fusión aprobada, de nuevo en `main`.
- No publicar `v1.0.0` sin aprobaciones externas, protección comprobada de ramas, acceso docente confirmado y recuperación/verificación de las evidencias experimentales originales del Integrante 1.
