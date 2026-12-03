"""API GeoRisk AI. Carga y valida un bundle de artefactos por proceso."""
from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier

from kmeans_service import Segmenter
from preprocesamiento_datos import GeoRiskPreprocessor
from visualizacion import register_results_endpoint

API_VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(os.environ.get("GEORISK_ARTIFACT_DIR", BASE_DIR))
REQUIRED_FILES = (
    "modelo_deslizamientos.joblib", "preprocesador_deslizamientos.joblib",
    "columnas_modelo.joblib", "metricas_evaluacion.json",
    "particion_evaluacion.json", "manifiesto_entrenamiento.json",
)
HASHED_MODEL_FILES = (
    "modelo_deslizamientos.joblib", "preprocesador_deslizamientos.joblib",
    "scaler.joblib", "columnas_modelo.joblib",
)


class ArtifactCompatibilityError(RuntimeError):
    """Bundle ausente, mezclado, modificado o fuera del esquema vigente."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _list_sha256(values: list[int]) -> str:
    return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


def _load_bundle(root: Path) -> dict[str, Any]:
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise ArtifactCompatibilityError(
            "Faltan artefactos del bundle vigente: " + ", ".join(missing) +
            ". No se usarán artefactos antiguos. Ejecuta los pasos de migración en "
            "docs/INTEGRANTE_2/MIGRACION_ARTEFACTOS.md y reinicia FastAPI."
        )

    try:
        manifest = json.loads((root / "manifiesto_entrenamiento.json").read_text(encoding="utf-8"))
        metrics = json.loads((root / "metricas_evaluacion.json").read_text(encoding="utf-8"))
        partition_path = root / manifest.get("partition_file", "particion_evaluacion.json")
        if partition_path.name != "particion_evaluacion.json" or not partition_path.is_file():
            raise ArtifactCompatibilityError("El manifiesto apunta a una partición ausente o no admitida.")
        partition = json.loads(partition_path.read_text(encoding="utf-8"))
    except ArtifactCompatibilityError:
        raise
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        raise ArtifactCompatibilityError(f"No se pudo leer el manifiesto, métricas o partición: {exc}") from exc

    if manifest.get("artifact_schema_version") != 2:
        raise ArtifactCompatibilityError(
            "Esquema de artefactos antiguo o no reconocido. Regenera con `python train_model.py --scenario B`."
        )
    required_hashes = set(HASHED_MODEL_FILES)
    artifact_hashes = manifest.get("artifact_sha256")
    if not isinstance(artifact_hashes, dict) or not required_hashes.issubset(artifact_hashes):
        raise ArtifactCompatibilityError("El manifiesto no contiene los hashes de todos los artefactos del modelo.")
    for filename in HASHED_MODEL_FILES:
        artifact_path = root / filename
        if not artifact_path.is_file():
            raise ArtifactCompatibilityError(f"Falta el artefacto requerido para validar el bundle: {filename}.")
        if _sha256(artifact_path) != artifact_hashes[filename]:
            raise ArtifactCompatibilityError(f"Hash incorrecto para {filename}; los artefactos no pertenecen al mismo entrenamiento.")

    if manifest.get("metrics_sha256") != _sha256(root / "metricas_evaluacion.json"):
        raise ArtifactCompatibilityError("metricas_evaluacion.json fue modificada o está obsoleta.")
    if manifest.get("partition_sha256") != _sha256(partition_path):
        raise ArtifactCompatibilityError("particion_evaluacion.json fue modificada o está obsoleta.")

    artifact_set_id = manifest.get("artifact_set_id")
    if not artifact_set_id or metrics.get("artifact_set_id") != artifact_set_id or partition.get("artifact_set_id") != artifact_set_id:
        raise ArtifactCompatibilityError("Modelo, métricas y partición tienen identificadores de entrenamiento diferentes.")
    if metrics.get("scenario") != manifest.get("scenario"):
        raise ArtifactCompatibilityError("El escenario de las métricas no coincide con el manifiesto.")
    if metrics.get("dataset_sha256") != manifest.get("dataset_sha256"):
        raise ArtifactCompatibilityError("Las métricas y el manifiesto refieren a datasets distintos.")
    if metrics.get("dataset_logical_sha256") != manifest.get("dataset_logical_sha256"):
        raise ArtifactCompatibilityError("Las firmas lógicas del dataset no coinciden.")
    if metrics.get("partition_id") != manifest.get("partition_id") or partition.get("partition_id") != manifest.get("partition_id"):
        raise ArtifactCompatibilityError("Los IDs de partición del manifiesto, métricas y partición no coinciden.")

    train_ids, eval_ids = partition.get("train_ids"), partition.get("evaluation_ids")
    if not isinstance(train_ids, list) or not isinstance(eval_ids, list):
        raise ArtifactCompatibilityError("La partición no contiene las listas de IDs requeridas.")
    if partition.get("train_ids_sha256") != _list_sha256(train_ids):
        raise ArtifactCompatibilityError("El hash de los IDs de entrenamiento no coincide.")
    if partition.get("evaluation_ids_sha256") != _list_sha256(eval_ids):
        raise ArtifactCompatibilityError("El hash de los IDs de evaluación no coincide.")
    if set(train_ids).intersection(eval_ids):
        raise ArtifactCompatibilityError("Hay IDs compartidos entre entrenamiento y evaluación.")
    if len(train_ids) + len(eval_ids) != manifest.get("records"):
        raise ArtifactCompatibilityError("El tamaño de la partición no coincide con el manifiesto.")
    if len(set(train_ids)) != len(train_ids) or len(set(eval_ids)) != len(eval_ids):
        raise ArtifactCompatibilityError("La partición contiene IDs duplicados.")
    if len(train_ids) != metrics.get("training_records"):
        raise ArtifactCompatibilityError("El tamaño de entrenamiento no coincide con las métricas.")
    if len(eval_ids) != metrics.get("evaluation_records"):
        raise ArtifactCompatibilityError("El tamaño de evaluación no coincide con las métricas.")
    if manifest.get("predictor_order") != metrics.get("predictor_order", manifest.get("predictor_order")):
        raise ArtifactCompatibilityError("El orden de predictores del manifiesto no coincide con las métricas.")

    try:
        columns = joblib.load(root / "columnas_modelo.joblib")
        model = joblib.load(root / "modelo_deslizamientos.joblib")
        preprocessor = joblib.load(root / "preprocesador_deslizamientos.joblib")
        scaler = joblib.load(root / "scaler.joblib")
    except Exception as exc:
        raise ArtifactCompatibilityError(f"No se pudieron cargar los artefactos verificados: {exc}") from exc

    if not isinstance(model, RandomForestClassifier):
        raise ArtifactCompatibilityError("El modelo cargado no es el Random Forest aprobado.")
    if list(model.classes_) != [0, 1]:
        raise ArtifactCompatibilityError("El orden de clases del Random Forest no permite interpretar probabilidades.")
    if not isinstance(preprocessor, GeoRiskPreprocessor):
        raise ArtifactCompatibilityError("El transformador cargado no es GeoRiskPreprocessor.")
    if list(columns) != manifest.get("predictor_order"):
        raise ArtifactCompatibilityError("columnas_modelo.joblib no coincide con el orden guardado en el manifiesto.")
    if list(preprocessor.get_feature_names_out()) != list(columns):
        raise ArtifactCompatibilityError("El transformador serializado produce otro orden de columnas.")
    if model.n_features_in_ != len(columns) or preprocessor.scaler_.n_features_in_ != len(columns):
        raise ArtifactCompatibilityError("El modelo y transformador esperan dimensiones incompatibles.")
    if not hasattr(scaler, "mean_") or not all(
        hasattr(preprocessor.scaler_, name) and
        (getattr(scaler, name) == getattr(preprocessor.scaler_, name)).all()
        for name in ("mean_", "scale_", "var_")
    ):
        raise ArtifactCompatibilityError("scaler.joblib no coincide con el scaler serializado en el transformador.")

    evaluation = metrics.get("evaluation_metrics")
    if not isinstance(evaluation, dict):
        raise ArtifactCompatibilityError("Las métricas de evaluación no tienen el formato esperado.")
    for key in ("accuracy", "f1_macro"):
        value = evaluation.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ArtifactCompatibilityError(f"Métrica {key} ausente o inválida.")

    return {"model": model, "preprocessor": preprocessor, "columns": list(columns),
            "manifest": manifest, "metrics": metrics, "partition": partition}


class DatosIngreso(BaseModel):
    precipitacion_24h_mm: float = Field(ge=0, allow_inf_nan=False)
    precipitacion_3d_mm: float = Field(ge=0, allow_inf_nan=False)
    precipitacion_7d_mm: float = Field(ge=0, allow_inf_nan=False)
    pendiente_grados: float = Field(ge=0, le=90, allow_inf_nan=False)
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


def clasificar(porcentaje: float) -> dict[str, Any]:
    for limite, nivel, color, alerta, acciones in NIVELES:
        if porcentaje < limite:
            return {
                "nivel_riesgo": nivel, "porcentaje": porcentaje, "color": color,
                "acciones": acciones, "indice": porcentaje, "nivel": nivel.upper(),
                "alerta": alerta, "accion": " ".join(acciones),
            }
    raise ValueError("El porcentaje de riesgo debe estar entre 0 y 100.")


def create_app(artifact_dir: Path | str | None = None, dataset_dir: Path | str | None = None) -> FastAPI:
    root = Path(artifact_dir or ARTIFACT_DIR)
    dataset_root = Path(dataset_dir or os.environ.get("GEORISK_DATASET_DIR", BASE_DIR))

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.bundle = _load_bundle(root)
        try:
            segmenter = Segmenter(root / "artifacts")
            manifest = application.state.bundle["manifest"]
            if (segmenter.metadata.get("scenario") != manifest.get("scenario")
                    or segmenter.metadata.get("dataset_logical_sha256") != manifest.get("dataset_logical_sha256")):
                raise ArtifactCompatibilityError("K-Means y Random Forest no corresponden al mismo escenario y dataset.")
            application.state.segmenter = segmenter
        except Exception:
            application.state.segmenter = None
        yield
        application.state.bundle = None
        application.state.segmenter = None

    application = FastAPI(title="Sistema de Alerta de Deslizamientos", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"], allow_headers=["*"],
    )

    @application.post("/predecir")
    def predecir_riesgo(datos: DatosIngreso, request: Request):
        bundle = getattr(request.app.state, "bundle", None)
        if bundle is None:
            raise HTTPException(status_code=503, detail="Los artefactos válidos no están cargados.")
        if not (datos.precipitacion_24h_mm <= datos.precipitacion_3d_mm <= datos.precipitacion_7d_mm):
            raise HTTPException(status_code=422, detail="Las precipitaciones acumuladas deben cumplir 24 h <= 3 días <= 7 días.")
        payload = datos.model_dump() if hasattr(datos, "model_dump") else datos.dict()
        try:
            transformed = bundle["preprocessor"].transform(pd.DataFrame([payload]))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        probabilities = bundle["model"].predict_proba(transformed)
        probability = float(probabilities[0][1])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise HTTPException(status_code=503, detail="El modelo produjo una probabilidad inválida.")
        result = clasificar(round(probability * 100, 2))
        result["probabilidad"] = probability
        segmenter = getattr(request.app.state, "segmenter", None)
        result["segmentacion"] = segmenter.predict({
            name: getattr(datos, name) for name in segmenter.metadata["features"]
        }) if segmenter is not None else None
        return result

    @application.get("/segmentacion")
    def info_segmentacion(request: Request):
        segmenter = getattr(request.app.state, "segmenter", None)
        if segmenter is None:
            raise HTTPException(status_code=503, detail="Modelo K-Means no disponible. Ejecuta train_kmeans.py --scenario B.")
        return segmenter.metadata

    @application.get("/info")
    def info_modelo(request: Request):
        bundle = getattr(request.app.state, "bundle", None)
        if bundle is None:
            raise HTTPException(status_code=503, detail="Los artefactos válidos no están cargados.")
        metrics, manifest, model = bundle["metrics"], bundle["manifest"], bundle["model"]
        evaluation = metrics["evaluation_metrics"]
        return {
            # Campos públicos anteriores que consume el frontend.
            "modelo": "Random Forest Classifier",
            "n_estimators": int(model.n_estimators),
            "accuracy": round(float(evaluation["accuracy"]), 4),
            "f1_macro": round(float(evaluation["f1_macro"]), 4),
            "version": API_VERSION,
            "dataset_size": int(manifest["records"]),
            "evaluado_en": str(manifest["partition_id"]),
            # Nuevos campos de procedencia y partición.
            "scenario": manifest["scenario"],
            "dataset_sha256": manifest["dataset_sha256"],
            "dataset_logical_sha256": manifest["dataset_logical_sha256"],
            "evaluated_size": int(metrics["evaluation_records"]),
            "partition_id": manifest["partition_id"],
            "artifact_set_id": manifest["artifact_set_id"],
        }

    register_results_endpoint(application, data_root=dataset_root)
    return application


app = create_app()
