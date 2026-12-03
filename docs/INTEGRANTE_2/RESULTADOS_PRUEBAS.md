# Resultados finales de comprobación — Integrante 2

Fecha: 3 de diciembre de 2026. Rama: `fix/preprocesamiento-datos`. PR: [#5](https://github.com/NORAHCIV-DEV/teletubis/pull/5).

## Ejecución reproducible B

- `python Dataset_10000_Bolivia_Sintetico_B.py`: 10.000 registros, semilla 42, etiquetas 0/1: 5.772/4.228 y cero incoherencias en acumulaciones de lluvia.
- El SHA físico histórico con CRLF permanece como `7cd2529e65571a0b6138639fe2f9bdf3a4101ee3353eb2a177e06d7fa8e28cc7`. La escritura portable UTF-8/LF produce `b85a0233be42d9c3ffd5b67a531f6152b5c003973863685e5a06beee076dcc46`; normalizar CRLF/CR a LF da esa misma firma lógica. Convertir los bytes LF a CRLF reproduce el SHA físico histórico.
- `python preprocesamiento_datos.py --scenario B`: 10.000 filas procesadas, 0 eliminadas, 0 incoherencias; se preservaron 1.008 eventos con lluvia semanal ≥500 mm.
- `python train_model.py --scenario B --output-dir artifacts`: accuracy 0,5885; F1 macro 0,5809; F1 binario 0,5246; recall 0,5373; falsos negativos 391.
- `python train_kmeans.py --scenario B --output-dir artifacts/artifacts`: k=4; silhouette 0,1817; 10.000 filas.
- El cargador de la API aceptó el bundle recién generado y verificó hashes, orden de predictores, métricas, scaler y partición.

## Pruebas

- GitHub Actions CI run [#8](https://github.com/NORAHCIV-DEV/teletubis/actions/runs/47038308607), commit `85c6b71eacfc093ee7ae3e2caaf05b1708832ddc`: ambos jobs aprobados. `pruebas-python`: 34 aprobadas; `build-frontend`: `npm ci` y `npm run build` aprobados.
- Las pruebas HTTP usan FastAPI TestClient contra la app ASGI. Verifican predicción válida 200; categoría desconocida, lluvias incoherentes, humedad fuera de rango, campos ausentes y cuerpo vacío 422; JSON, probabilidad y bandas de riesgo; `/info` conserva campos antiguos y concuerda con las métricas del bundle; fallos de manifiesto/hash; `/segmentacion` disponible y respuesta controlada cuando falta K-Means.
- En el equipo local: `python -m pytest -q` dio 30 aprobadas y 1 módulo omitido porque está instalado Starlette 1.x, que requiere el paquete `httpx2` ausente. No fue posible instalarlo por falta de conexión a PyPI. El CI usa las dependencias fijadas y ejecutó las 34 pruebas sin omisiones.
- `python -m pip check`, `py_compile`, `git diff --check` y `git check-ignore` aprobados. El frontend no pudo compilarse localmente porque npm no está instalado; se verificó en CI.

## Compatibilidad y límites

- `/info` mantiene `modelo`, `n_estimators`, `accuracy`, `f1_macro`, `version`, `dataset_size` y `evaluado_en`; agrega escenario, hashes, tamaño de evaluación, partición y `artifact_set_id`.
- Los artefactos antiguos/incompletos se rechazan al iniciar el servicio. Para regenerar y reiniciar, seguir `MIGRACION_ARTEFACTOS.md`.
- Se exige indicar `--scenario A|B` y no hay fallback automático entre escenarios.
- SMOTE después de One-Hot puede crear columnas dummy fraccionarias; se conserva la metodología y los hiperparámetros aprobados y se documenta la limitación.
- `GET /resultados` no se implementa aquí; los consumidores deben usar la partición y métricas persistidas, sin reconstruir el holdout.
- Las comprobaciones HTTP son solicitudes ASGI con TestClient; no se afirma haber validado un servidor Uvicorn externo. La comparación A/B tampoco atribuye causalmente diferencias a la limpieza.
