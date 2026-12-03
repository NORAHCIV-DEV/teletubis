# Manual técnico y de demostración

## Arranque con Docker
Requiere Docker con Compose v2. Desde el directorio raíz de la rama que contiene los Dockerfiles:

```bash
docker compose up --build -d
docker compose ps
docker compose logs backend
```

El backend genera B y entrena sus artefactos durante la construcción de la imagen. No se entrena en cada consulta. El frontend se sirve como compilación estática en http://localhost:5173; API y Swagger en http://localhost:8000 y http://localhost:8000/docs. Puertos publicados solo en la interfaz local. NGINX se ejecuta como usuario sin privilegios y escucha en el puerto interno 8080; el puerto 5173 de la computadora no cambia. No es un despliegue de producción. La base NGINX se fija por digest; para reproducibilidad estricta, registrar también los identificadores de las bases de Python y Node. El contenedor Python verifica las versiones y hashes de dependencias directas y transitivas mediante `requirements-runtime-linux-py311.lock` (Python 3.11, Linux x86_64).

Consultar /health (200 si bundle y segmentación coherentes; 503 si degradado). /info identifica modelo y partición; /resultados permite verificar métricas; /segmentacion describe clusters. Para detener: docker compose down.

## Arranque sin Docker
Python 3.11, Node 22, requirements.txt. Generar B, ejecutar train_model.py --scenario B y train_kmeans.py --scenario B. Iniciar python -m uvicorn deployment:app --port 8000. En frontend: npm ci, npm run dev.

## Demostración
Ingresar lluvia 24h=10, 3d=35, 7d=100 mm, pendiente=30°, elevación=2500 m, humedad=60%, La Paz, Arcilloso, Sedimentaria. Mostrar la predicción y el perfil, después Resultados y su matriz de confusión. Introducir acumulados incoherentes y comprobar el rechazo de la API. Presentar siempre la probabilidad como salida de un modelo sintético, no como pronóstico operativo.

## Aceptación final
Comprobar instalación limpia, HTTP real, navegador, métricas de la partición persistida, compatibilidad de artefactos, PR y revisiones, SonarCloud, protección de ramas, acceso docente y tag anotado. El presente manual no certifica que esas comprobaciones ya se hayan ejecutado.
