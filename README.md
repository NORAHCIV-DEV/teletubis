# GeoRisk AI - Sistema de Alerta de Deslizamientos

Proyecto académico de la materia **Minería de Datos** en UNIFRANZ. Su objetivo es explorar patrones geoclimáticos y evaluar clasificadores sobre datos sintéticos de Bolivia. No es un sistema de alerta operativa ni una validación del riesgo real.

## Entregables finales — Minería de Datos

Documentación académica final del proyecto GeoRisk AI, desarrollado bajo la metodología CRISP-DM. La [guía de entrega y reproducción](docs/ENTREGA_FINAL/README.md) conecta los capítulos del informe con los notebooks y las fuentes de cada resultado.

| Entregable | Archivo |
| --- | --- |
| Documento final del proyecto | [Ver informe PDF](docs/ENTREGA_FINAL/GEORISK_AI_DOCUMENTO_FINAL.pdf) |
| Presentación final editable | [Descargar PowerPoint](docs/ENTREGA_FINAL/GEORISK_AI_PRESENTACION_FINAL.pptx) |
| Presentación final en PDF | [Ver presentación PDF](docs/ENTREGA_FINAL/GEORISK_AI_PRESENTACION_FINAL.pdf) |

## Equipo y trazabilidad

| Integrante | Usuario GitHub | Rol | Rama / aporte |
|---|---|---|---|
| Integrante 1 (nombre por confirmar) | `@NORAHCIV-DEV` | Administrador | [PR #2](https://github.com/NORAHCIV-DEV/teletubis/pull/2) integrado; la implementación experimental original en `feat/optimizacion-random-forest` no está publicada |
| Integrante 2 (nombre por confirmar) | `@foxliyon26-alt` | Colaborador | `fix/preprocesamiento-datos`: calidad, escenario B y preprocesamiento ([PR #5](https://github.com/NORAHCIV-DEV/teletubis/pull/5) integrado) |
| Jadde Jhalenny Choque Chavez | `@JADDE2005` | Colaborador | `feat/analisis-sensibilidad`: EDA y sensibilidad A/B ([PR #4](https://github.com/NORAHCIV-DEV/teletubis/pull/4) integrado) |
| Clareth Machicado Huanca | `@clarethmachicadohuanca73-collab` | Colaborador | `feat/comparacion-algoritmos`: evaluación supervisada y K-Means ([PR #7](https://github.com/NORAHCIV-DEV/teletubis/pull/7) integrado) |
| Integrante 5 (nombre por confirmar) | `@ejuanangel31-coder` | Colaborador | `feat/visualizacion-resultados`: resultados y Data Storytelling ([PR #6](https://github.com/NORAHCIV-DEV/teletubis/pull/6) integrado) |

> Los nombres completos y usuarios pendientes deben ser completados por sus
> propietarios. Cada integrante debe realizar commits y abrir su Pull Request desde
> su propia cuenta para conservar la evidencia individual exigida por la materia.

El equipo usa `main` para entregas estables, `develop` para integracion y ramas
`feat/*` o `fix/*` para cada aporte. Consulta [CONTRIBUTING.md](CONTRIBUTING.md)
para el flujo completo, validaciones y versionamiento SemVer.

## Mapa CRISP-DM: fase → archivo

| Fase | Dónde revisarla | Qué muestra |
|---|---|---|
| Comprensión del negocio | [Notebook CRISP-DM](Alerta_Deslizamientos_CRISP_DM.ipynb) | Problema de deslizamientos, alcance académico y objetivo de la demostración. |
| Comprensión de los datos | [Ficha de datos](docs/CIERRE_PROFESIONAL/DATASHEET.md), [generador A](Dataset_10000_Bolivia_Sintetico.py) y [generador B](Dataset_10000_Bolivia_Sintetico_B.py) | Origen, variables y diferencias entre el escenario histórico A y el corregido B. |
| Preparación de los datos | [Preprocesamiento](preprocesamiento_datos.py) y [notebook de sensibilidad](notebooks/Analisis_Sensibilidad_GeoRisk_AI.ipynb) | Validación de lluvia, tratamiento de variables y análisis exploratorio de los escenarios. |
| Modelado | [Random Forest](train_model.py), [K-Means](train_kmeans.py) y [notebook K-Means](notebooks/H4_Entrega_KMeans_GeoRisk_AI.ipynb) | Clasificación académica y segmentación descriptiva en cuatro perfiles geoclimáticos. |
| Evaluación | [Notebook comparativo A/B](notebooks/Evaluacion_Comparativa_AB.ipynb) y [ficha del modelo](docs/CIERRE_PROFESIONAL/MODEL_CARD.md) | Métricas, limitaciones y separación entre el experimento y el modelo servido. |
| Despliegue | [Manual de demostración](docs/CIERRE_PROFESIONAL/MANUAL.md), [API](deployment.py) y [Docker Compose](compose.yaml) | Arranque local, consulta en la interfaz y comprobaciones de disponibilidad. |

## Qué hace el sistema

El usuario ingresa datos como lluvia acumulada, pendiente del terreno, tipo de suelo, etc. El sistema procesa eso con un modelo de Machine Learning (Random Forest) y devuelve un nivel de riesgo: Bajo, Moderado, Alto o Muy Alto. En la misma evaluación, K-Means asigna un perfil geoclimático y permite comparar el registro con observaciones de características similares.

La interfaz muestra el cluster asignado en el resultado principal, conserva el segmento en el historial y ofrece una vista de análisis con la distribución de observaciones y cuatro perfiles aprendidos. La comparación Silhouette/WCSS se conserva como diagnóstico del modelo y la vista aplica una narrativa H4 basada en Data Storytelling y principios Gestalt.

Los cuatro perfiles tienen nombres basados en su rasgo dominante: **Saturación por lluvia acumulada**, **Lluvia reciente de alta intensidad**, **Valles de menor elevación** y **Altiplano de gran elevación**. El módulo K-Means explica además cómo se generaron las 10.000 observaciones y qué representa cada variable.

## Tecnologías

- **Frontend:** React + Vite
- **Backend:** FastAPI (Python)
- **ML:** Random Forest + segmentación K-Means con scikit-learn
- **Metodología:** CRISP-DM

## Cómo ejecutar

### 1. Backend (FastAPI)
```bash
git clone https://github.com/NORAHCIV-DEV/teletubis.git
cd teletubis
git switch main
python -m pip install -r requirements.txt
python Dataset_10000_Bolivia_Sintetico_B.py
python preprocesamiento_datos.py --scenario B
python train_model.py --scenario B
python train_kmeans.py --scenario B
uvicorn deployment:app --port 8000
```

### 2. Frontend (React)
```bash
cd frontend
npm ci
npm run dev
```

El frontend corre en `http://localhost:5173` y el backend en `http://localhost:8000`.

### 3. Docker Compose (demostración local)

```bash
docker compose config
docker compose up --build -d --wait
docker compose ps
python tests/e2e_demo.py
```

La demo construye el escenario B y los artefactos durante el arranque. El [manual de demostración](docs/CIERRE_PROFESIONAL/MANUAL.md) recoge las instrucciones de navegador, diagnóstico y apagado.

| Ruta | Uso |
|---|---|
| `GET /health` | Disponibilidad y procedencia de los artefactos |
| `GET /info` | Identidad del modelo y métricas de su partición |
| `GET /resultados` | Matriz de confusión, métricas y bandas verificadas |
| `GET /segmentacion` | Perfiles descriptivos de K-Means |
| `POST /predecir` | Probabilidad estimada y banda académica (25 %, 50 %, 75 %) |
| `GET /docs` | Contrato y prueba interactiva de la API |

## Estructura del proyecto
```
teletubis/
├── app.py                    # API FastAPI
├── train_model.py            # Entrenamiento del modelo
├── train_kmeans.py           # Entrenamiento de segmentos K-Means
├── kmeans_service.py         # Pipeline y clasificación de segmentos
├── docs/KMEANS_INTEGRACION.md
├── Dataset_10000_Bolivia_Sintetico.py   # Generador del dataset
├── Alerta_Deslizamientos_CRISP_DM.ipynb # Notebook con el análisis
├── H4_Entrega_KMeans_GeoRisk_AI.ipynb    # Entrega H4 ejecutada de clusterización K-Means
├── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx           # Componente principal
│   │   └── components/
│   │       ├── MapaZonas.jsx
│   │       ├── Historial.jsx
│   │       ├── Configuracion.jsx
│   │       ├── Segmentacion.jsx
│   │       └── Resultados.jsx
│   └── package.json
└── .gitignore
```

## Notas
- Los archivos `.joblib` (modelo entrenado) no se suben a git porque pesan mucho. Hay que generarlos corriendo `train_model.py`.
- El dataset `.csv` tampoco se sube por el mismo motivo. Se genera con `Dataset_10000_Bolivia_Sintetico.py`.
- Los artefactos de K-Means se generan dentro de `artifacts/` y tampoco se versionan.

### Calidad y preprocesamiento de datos

`preprocesamiento_datos.py` separa la validación determinista de la transformación estadística. Medianas, modas, codificación y escalado se ajustan en entrenamiento. La winsorización está desactivada por defecto para preservar extremos plausibles. K-Means utiliza seis predictores numéricos sin depender de la etiqueta.

El escenario A conserva el generador histórico: 10.000 filas (5.618 negativas, 4.382 positivas) y 4.755 incoherencias de lluvia acumulada. B tiene 10.000 filas (5.772 negativas, 4.228 positivas), cero incoherencias y hash portátil `b85a0233be42d9c3ffd5b67a531f6152b5c003973863685e5a06beee076dcc46`. Son datasets sintéticos independientes, no observaciones pareadas. Para ejecutar A, usar su generador original y seleccionar `--scenario A` en los tres comandos de preprocesamiento y entrenamiento. No mezclar artefactos de escenarios distintos.

La API usa un bundle con manifiesto, hashes, transformador serializado e identificadores de evaluación. `GET /info` y `GET /resultados` utilizan el mismo conjunto de artefactos; `POST /predecir` entrega bandas derivadas de probabilidades; `GET /segmentacion` describe perfiles, no clases de riesgo real.

Consultar [migración de artefactos](docs/INTEGRANTE_2/MIGRACION_ARTEFACTOS.md) y [contrato de visualización](docs/INTEGRANTE_5/CONTRATO_VISUALIZACION.md).

## Entrega H4: Notebook de K-Means y perfiles geoclimáticos

### Documentación y resultados

- [Notebook reproducible (K=4)](notebooks/H4_Entrega_KMeans_GeoRisk_AI.ipynb): descripción de variables, método del codo, Silhouette, visualizaciones, perfiles y nombres descriptivos de los clusters. Si falta el CSV sintético, el notebook lo genera con el script del repositorio.
- [Informe de K-Means](docs/INFORME_KMEANS_PARA_GITHUB.md): tabla de variables, características de cada cluster, resultados y limitaciones.
- El historial del frontend incluye el cluster y el nombre del segmento, y permite exportar los resultados a CSV.
- El archivo `H4_Entrega_KMeans_GeoRisk_AI.ipynb` contiene la preparación de datos, selección de K, visualizaciones, interpretación y conclusión de la entrega académica H4.

### Cómo ejecutar el notebook

1. Instalar las dependencias:

   `python -m pip install -r requirements.txt notebook`

2. Iniciar Jupyter Notebook:

   `python -m notebook`

3. Abrir `notebooks/H4_Entrega_KMeans_GeoRisk_AI.ipynb`.
4. Seleccionar **Run All** para ejecutar todas las celdas.

### Interpretación de los resultados

Se utilizan cuatro clusters (K=4) para la práctica académica y la interpretación de perfiles geoclimáticos.

El criterio Silhouette puede favorecer otra cantidad de clusters. Los datos utilizados son sintéticos y los grupos obtenidos no representan alertas reales de deslizamiento.

## Reproducir el analisis H4 de K-Means

Requisitos: Python 3.11 y las dependencias del proyecto.

1. Instalar dependencias:
   python -m pip install -r requirements.txt
   python -m pip install notebook ipykernel

2. Generar los 10000 registros sinteticos:
   python Dataset_10000_Bolivia_Sintetico.py

3. Iniciar Jupyter:
   python -m notebook

4. Abrir notebooks/H4_Entrega_KMeans_GeoRisk_AI.ipynb y seleccionar Run All.

El notebook utiliza K=4 para describir cuatro perfiles geoclimaticos.
El coeficiente Silhouette puede favorecer K=2.
Los datos son sinteticos y los clusters no representan alertas reales.



## Evaluación, pruebas y alcance de la entrega

El clasificador servido conserva Random Forest (100 árboles, Gini, profundidad 5, min_samples_split 10, class_weight balanced, semilla 42). SMOTE convencional después de One-Hot puede generar valores fraccionarios en variables dummy; es una limitación documentada. La evaluación de Árbol de Decisión y Regresión Logística es experimental, no sustituye automáticamente el modelo activo. No comparar métricas de particiones distintas como si fueran un experimento controlado.

Arquitectura cliente-servidor: React/Vite consume FastAPI; los scripts de entrenamiento generan los artefactos que el backend valida al iniciar. El flujo sigue CRISP-DM (comprensión del negocio y datos, preparación, modelado, evaluación y despliegue académico).

```bash
python -m pip install -r requirements-test.txt
python -m pip check
python -m pytest -q
cd frontend
npm ci
npm run lint
npm run build
```

### Evidencias y alcance académico

- [Notebook CRISP-DM (protocolo histórico)](Alerta_Deslizamientos_CRISP_DM.ipynb) y [notebook de sensibilidad](notebooks/Analisis_Sensibilidad_GeoRisk_AI.ipynb).
- Árbol de Decisión, Regresión Logística y Dummy se comparan en el [PR #7](https://github.com/NORAHCIV-DEV/teletubis/pull/7). Sus particiones y métricas no son las del bundle servido.
- [Manual técnico y de demostración](docs/CIERRE_PROFESIONAL/MANUAL.md), [Model Card](docs/CIERRE_PROFESIONAL/MODEL_CARD.md), [Datasheet](docs/CIERRE_PROFESIONAL/DATASHEET.md) y [evidencias de validación](docs/CIERRE_PROFESIONAL/EVIDENCIAS.md). Tras actualizar las dependencias, [regenera los artefactos locales](docs/CIERRE_PROFESIONAL/MIGRACION_DEPENDENCIAS.md) antes de iniciar el backend.
- Cambios administrativos del [PR #8](https://github.com/NORAHCIV-DEV/teletubis/pull/8) integrados en develop. Ver estado actual y checks de [PR #9](https://github.com/NORAHCIV-DEV/teletubis/pull/9) y [PR #10](https://github.com/NORAHCIV-DEV/teletubis/pull/10) en GitHub.

En una regeneración del escenario B con Python 3.11, el bundle servido obtuvo accuracy de 0,6015 y F1 macro de 0,5935; la matriz fue TN=742, FP=419, FN=378, TP=461 (2.000 registros). K-Means (K=4) obtuvo Silhouette de 0,1817. Se trata de métricas de datos sintéticos, no evidencia de detección real. Para el artefacto que esté ejecutándose, consultar sus manifiestos y las rutas `/info` y `/resultados`.
