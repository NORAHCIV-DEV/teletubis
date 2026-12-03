# Migración de dependencias del servicio

El entorno de servicio utiliza Python 3.11, FastAPI 0.165.1, Starlette 1.10.0, AnyIO 4.16.0, scikit-learn 1.5.2 e imbalanced-learn 0.12.4. Las pruebas incluyen HTTPX 0.29.0. La configuración de Random Forest no cambia.

## Instalación y artefactos

El contenedor instala `requirements-runtime-linux-py311.lock` y CI instala `requirements-test-served-linux-py311.lock`; ambos comprueban los hashes y usan ruedas en Linux x86_64. La revisión local con `pip-audit` no encontró vulnerabilidades conocidas en esos dos archivos de bloqueo; no sustituye el análisis de la imagen ni el control de SonarCloud. Para volver a resolver los archivos desde las listas de dependencias raíz:

```sh
uv pip compile requirements.txt --generate-hashes --python-version 3.11 --python-platform x86_64-manylinux_2_28 --only-binary :all: -o requirements-runtime-linux-py311.lock
uv pip compile requirements-test.txt --generate-hashes --python-version 3.11 --python-platform x86_64-manylinux_2_28 --only-binary :all: -o requirements-test-served-linux-py311.lock
```

**No reutilizar archivos joblib de scikit-learn 1.3.2 en 1.5.2.** La carga puede devolver resultados, pero scikit-learn avisa que no garantiza compatibilidad entre versiones. Reconstruir la imagen con `docker compose build` o, en un checkout limpio, regenerar juntos los artefactos y manifiestos de los dos modelos:

```sh
python Dataset_10000_Bolivia_Sintetico_B.py
python preprocesamiento_datos.py --scenario B
python train_model.py --scenario B
python train_kmeans.py --scenario B
```

No cargar archivos joblib de fuentes no confiables ni combinar artefactos de escenarios distintos. La reconstrucción local de B conservó exactitud 0,6015, F1 macro 0,5935 y 378 falsos negativos en la partición de evaluación; K-Means conservó Silhouette 0,1817 con k=4. Los identificadores de artefactos pueden cambiar.

## Evidencia histórica

`requirements-test-linux-py311.lock` conserva, sin cambios, las versiones del experimento complementario de Random Forest A/B de PR #10. No se emplea para ejecutar el servicio ni el CI de backend actual. Los resultados de la migración del servicio no sustituyen las evidencias experimentales históricas.

El workflow complementario de Random Forest usa `requirements-rf-ci-linux-py311.lock` (scikit-learn 1.5.2) para ejecutar el mismo protocolo con dependencias auditadas. El lock anterior sigue disponible para auditar resultados históricos. No regenerar los archivos históricos ni comparar byte a byte entre versiones distintas; cada artefacto nuevo incluye su entorno.
