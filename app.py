import json
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from kmeans_service import Segmenter
from preprocesamiento_datos import GeoRiskPreprocessor

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(os.environ.get("GEORISK_ARTIFACT_DIR", BASE_DIR))

app = FastAPI(title="Sistema de Alerta de Deslizamientos")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar artefactos reproducibles (transformador ajustado solo en train).
try:
    modelo = joblib.load(ARTIFACT_DIR / "modelo_deslizamientos.joblib")
    preprocesador: GeoRiskPreprocessor = joblib.load(
        ARTIFACT_DIR / "preprocesador_deslizamientos.joblib"
    )
    columnas = joblib.load(ARTIFACT_DIR / "columnas_modelo.joblib")
except Exception as e:
    raise RuntimeError(
        f"No se pudieron cargar los modelos ({e}). Ejecuta train_model.py primero."
    ) from e

try:
    segmenter = Segmenter(ARTIFACT_DIR / "artifacts")
except Exception:
    segmenter = None


class DatosIngreso(BaseModel):
    precipitacion_24h_mm: float = Field(ge=0, allow_inf_nan=False)
    precipitacion_3d_mm: float = Field(ge=0, allow_inf_nan=False)
    precipitacion_7d_mm: float = Field(ge=0, allow_inf_nan=False)
    pendiente_grados: float = Field(ge=0, le=90)
    elevacion_m: float = Field(ge=0, le=9000, allow_inf_nan=False)
    humedad_pct: float = Field(ge=0, le=100, allow_inf_nan=False)
    departamento: str
    tipo_suelo: str
    geologia: str


NIVELES = [
    (25, "Bajo", "#4caf50", "Sin alerta", ["Monitoreo rutinario."]),
    (50, "Moderado", "#ff9800", "Vigilancia", ["Aumentar la frecuencia de monitoreo.", "Informar a las autoridades locales."]),
    (75, "Alto", "#f44336", "Alerta preventiva", ["Activar el protocolo de emergencia.", "Preparar la evacuación preventiva."]),
    (101, "Muy Alto", "#b71c1c", "Evacuación", ["Evacuación inmediata de la zona.", "Notificar a Defensa Civil."]),
]


def clasificar(porcentaje: float) -> dict:
    for limite, nivel, color, alerta, acciones in NIVELES:
        if porcentaje < limite:
            return {
                "nivel_riesgo": nivel,
                "porcentaje": porcentaje,
                "color": color,
                "acciones": acciones,
                # Campos anteriores, usados por static/script.js
                "indice": porcentaje,
                "nivel": nivel.upper(),
                "alerta": alerta,
                "accion": " ".join(acciones),
            }




@app.post("/predecir")
def predecir_riesgo(datos: DatosIngreso):
    if not (datos.precipitacion_24h_mm <= datos.precipitacion_3d_mm <= datos.precipitacion_7d_mm):
        raise HTTPException(
            status_code=422,
            detail="Las precipitaciones acumuladas deben cumplir 24 h <= 3 días <= 7 días.",
        )
    payload = datos.model_dump() if hasattr(datos, "model_dump") else datos.dict()
    X = pd.DataFrame([payload])
    try:
        transformed = preprocesador.transform(X)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    probabilidad = float(modelo.predict_proba(transformed)[0][1])
    resultado = clasificar(round(probabilidad * 100, 2))
    resultado["segmentacion"] = segmenter.predict({
        nombre: getattr(datos, nombre) for nombre in segmenter.metadata["features"]
    }) if segmenter is not None else None
    return resultado


@app.get("/segmentacion")
def info_segmentacion():
    if segmenter is None:
        raise HTTPException(status_code=503, detail="Modelo K-Means no disponible. Ejecuta train_kmeans.py")
    return segmenter.metadata


@app.get("/info")
def info_modelo():
    metrics_path = ARTIFACT_DIR / "metricas_evaluacion.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=503, detail="No se encontró el manifiesto de evaluación del modelo")
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    evaluation = m["evaluation_metrics"]
    return {
        "modelo": "Random Forest Classifier",
        "n_estimators": int(modelo.n_estimators),
        "accuracy": round(evaluation["accuracy"], 4),
        "f1_macro": round(evaluation["f1_macro"], 4),
        "scenario": m["scenario"],
        "dataset_sha256": m["dataset_sha256"],
        "dataset_size": m["records"],
        "evaluated_size": m["evaluation_records"],
        "evaluado_en": m["partition_id"],
    }
