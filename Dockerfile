FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements-runtime-linux-py311.lock ./
RUN python -m pip install --no-cache-dir --only-binary=:all: --require-hashes -r requirements-runtime-linux-py311.lock && python -m pip check
COPY app.py deployment.py preprocesamiento_datos.py visualizacion.py kmeans_service.py train_model.py train_kmeans.py Dataset_10000_Bolivia_Sintetico_B.py ./
RUN useradd --uid 10001 --create-home georisk && chown -R georisk:georisk /app
USER georisk
RUN python Dataset_10000_Bolivia_Sintetico_B.py && python train_model.py --scenario B && python train_kmeans.py --scenario B
EXPOSE 8000
CMD ["python","-m","uvicorn","deployment:app","--host","0.0.0.0","--port","8000"]
