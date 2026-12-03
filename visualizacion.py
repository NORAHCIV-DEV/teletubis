"""Resultados reproducibles para el modelo que sirve la API."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from fastapi import HTTPException, Request


class ResultsUnavailable(ValueError):
    """No hay evidencia suficiente para publicar resultados verificables."""


def register_results_endpoint(
    application: Any,
    *,
    data_root: Path | str,
    legacy_model: Any | None = None,
    legacy_scaler: Any | None = None,
    legacy_columns: list[str] | None = None,
) -> None:
    """Registra GET /resultados para el contrato con manifiesto y el legado explícito."""
    data_root = Path(data_root)
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    cache_lock = RLock()

    @application.get("/resultados")
    def resultados(request: Request):
        bundle = getattr(request.app.state, "bundle", None)
        try:
            if bundle is not None:
                manifest = bundle.get("manifest", {})
                dataset_name = manifest.get("dataset_file")
                dataset_path = data_root / str(dataset_name or "")
                dataset_hash = _sha256(dataset_path)
                key = (str(manifest.get("artifact_set_id", "")), dataset_hash, str(dataset_path.resolve()))
                with cache_lock:
                    if key not in cache:
                        cache.clear()
                        cache[key] = build_verified_results(bundle, dataset_path)
                    return cache[key]

            # Nunca reconstruir el split 80/20 si el directorio ya declara el contrato nuevo.
            if any((data_root / name).exists() for name in (
                "manifiesto_entrenamiento.json", "metricas_evaluacion.json", "particion_evaluacion.json"
            )):
                raise ResultsUnavailable(
                    "Se detectó un bundle con manifiesto, pero la API no lo cargó como conjunto validado."
                )
            if legacy_model is None or legacy_scaler is None or legacy_columns is None:
                raise ResultsUnavailable("El bundle vigente no está cargado.")
            dataset_path = data_root / SCENARIO_DATASETS["A"]
            model_path = data_root / "modelo_deslizamientos.joblib"
            scaler_path = data_root / "scaler.joblib"
            key = (_sha256(dataset_path), _optional_sha256(model_path), _optional_sha256(scaler_path))
            with cache_lock:
                if key not in cache:
                    cache.clear()
                    cache[key] = build_legacy_results(legacy_model, legacy_scaler, legacy_columns, dataset_path)
                return cache[key]
        except (OSError, ResultsUnavailable) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc


SCENARIO_DATASETS = {
    "A": "Dataset_10000_Bolivia_Sintetico.csv",
    "B": "Dataset_10000_Bolivia_Sintetico_B.csv",
}
RISK_BANDS = ((0, 25, "Bajo"), (25, 50, "Moderado"), (50, 75, "Alto"), (75, 101, "Muy Alto"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _optional_sha256(path: Path) -> str:
    return _sha256(path) if path.is_file() else "missing"


def _logical_csv_sha256(path: Path) -> str:
    content = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(content).hexdigest()


def _finite(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ResultsUnavailable("El cálculo produjo un valor no finito.")
    return number


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    try:
        auc = _finite(roc_auc_score(y_true, probabilities))
    except ValueError:
        auc = None
    return {
        "accuracy": _finite(accuracy_score(y_true, y_pred)),
        "precision": _finite(precision_score(y_true, y_pred, zero_division=0)),
        "recall": _finite(recall_score(y_true, y_pred, zero_division=0)),
        "f1_binario": _finite(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": _finite(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": auc,
        "matriz_confusion_tn_fp_fn_tp": [[tn, fp], [fn, tp]],
        "registros_evaluados": int(len(y_true)),
    }


def _risk_bands(y_true: np.ndarray, probabilities: np.ndarray) -> list[dict[str, Any]]:
    values = np.asarray(probabilities, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ResultsUnavailable("Probabilidades fuera del dominio [0, 1].")
    percent = np.asarray([round(float(p) * 100, 2) for p in values])
    bands = []
    for lower, upper, name in RISK_BANDS:
        selected = (percent >= lower) & (percent < upper)
        count = int(selected.sum())
        events = int(np.asarray(y_true)[selected].sum()) if count else 0
        bands.append({
            "nivel": name,
            "limite_inferior_pct": lower,
            "limite_superior_pct": 100 if name == "Muy Alto" else upper,
            "registros": count,
            "eventos": events,
            "tasa_evento_pct": round(100 * events / count, 2) if count else None,
        })
    return bands


def _department_summary(frame: pd.DataFrame, y_true: np.ndarray) -> list[dict[str, Any]]:
    if "departamento" not in frame:
        return []
    summary = frame[["departamento"]].copy()
    summary["evento"] = np.asarray(y_true, dtype=int)
    rows = []
    for department, group in summary.groupby("departamento", dropna=False, sort=True):
        count = int(len(group))
        events = int(group["evento"].sum())
        rows.append({
            "departamento": "Sin dato" if pd.isna(department) else str(department),
            "registros": count,
            "eventos": events,
            "tasa_evento_pct": round(100 * events / count, 2) if count else None,
        })
    return rows


def _check_stored_metrics(calculated: dict[str, Any], stored: dict[str, Any]) -> None:
    for key in ("accuracy", "precision", "recall", "f1_binario", "f1_macro"):
        value = stored.get(key)
        if not isinstance(value, (int, float)) or not math.isclose(
            float(value), calculated[key], rel_tol=0, abs_tol=1e-12
        ):
            raise ResultsUnavailable(f"La métrica {key} no se reproduce con el modelo y la partición guardados.")
    saved_matrix = stored.get("matriz_confusion_tn_fp_fn_tp")
    if saved_matrix is not None and saved_matrix != calculated["matriz_confusion_tn_fp_fn_tp"]:
        raise ResultsUnavailable("La matriz de confusión no coincide con las predicciones reproducidas.")


def _read_clean_dataset(dataset_path: Path, scenario: str) -> pd.DataFrame:
    try:
        from preprocesamiento_datos import validate_and_clean_dataset

        raw = pd.read_csv(dataset_path)
        generator_version = "scenario-b-coherent-rain-v1" if scenario == "B" else "original-scenario-a"
        cleaned, _ = validate_and_clean_dataset(
            raw, dataset_path=dataset_path, scenario=scenario, generator_version=generator_version
        )
        return cleaned
    except Exception as exc:
        raise ResultsUnavailable(f"No se pudo validar el dataset del manifiesto: {exc}") from exc


def build_verified_results(bundle: dict[str, Any], dataset_path: Path | str) -> dict[str, Any]:
    """Reproduce métricas usando solo IDs de evaluación persistidos en el bundle."""
    dataset_path = Path(dataset_path)
    manifest = bundle.get("manifest", {})
    metrics_report = bundle.get("metrics", {})
    partition = bundle.get("partition", {})
    scenario = manifest.get("scenario")
    expected_filename = SCENARIO_DATASETS.get(scenario)
    if not expected_filename or manifest.get("dataset_file") != expected_filename:
        raise ResultsUnavailable("El escenario y el archivo de datos del manifiesto no coinciden.")
    if dataset_path.name != expected_filename or not dataset_path.is_file():
        raise ResultsUnavailable("No está disponible el dataset identificado por el manifiesto.")
    physical_hash = _sha256(dataset_path)
    logical_hash = _logical_csv_sha256(dataset_path)
    if physical_hash != manifest.get("dataset_sha256"):
        raise ResultsUnavailable("El hash físico del dataset no coincide con el manifiesto.")
    if logical_hash != manifest.get("dataset_logical_sha256"):
        raise ResultsUnavailable("La firma lógica del dataset no coincide con el manifiesto.")
    if manifest.get("artifact_set_id") != metrics_report.get("artifact_set_id"):
        raise ResultsUnavailable("El modelo y las métricas pertenecen a conjuntos de artefactos distintos.")
    if manifest.get("partition_id") != partition.get("partition_id") or metrics_report.get("partition_id") != partition.get("partition_id"):
        raise ResultsUnavailable("La partición no corresponde a las métricas y al manifiesto cargados.")

    frame = _read_clean_dataset(dataset_path, scenario)
    if len(frame) != manifest.get("records"):
        raise ResultsUnavailable("El número de registros limpios no coincide con el manifiesto.")
    if "id_registro" in frame:
        identifiers = frame["id_registro"].astype(int)
    else:
        identifiers = pd.Series(range(len(frame)), index=frame.index, dtype="int64")
    if identifiers.duplicated().any():
        raise ResultsUnavailable("El dataset limpio contiene identificadores duplicados.")
    evaluation_ids = partition.get("evaluation_ids")
    if not isinstance(evaluation_ids, list) or not evaluation_ids:
        raise ResultsUnavailable("La partición guardada no contiene IDs de evaluación.")
    if len(set(evaluation_ids)) != len(evaluation_ids):
        raise ResultsUnavailable("La partición contiene IDs de evaluación duplicados.")
    positions = {int(identifier): index for index, identifier in enumerate(identifiers.tolist())}
    missing_ids = [identifier for identifier in evaluation_ids if int(identifier) not in positions]
    if missing_ids:
        raise ResultsUnavailable("Hay IDs de evaluación que no existen en el dataset verificado.")
    evaluation = frame.iloc[[positions[int(identifier)] for identifier in evaluation_ids]].copy()
    if len(evaluation) != metrics_report.get("evaluation_records"):
        raise ResultsUnavailable("El tamaño de la evaluación no coincide con el manifiesto.")

    target = "deslizamiento_ocurrido"
    raw_features = evaluation[[
        "precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm",
        "pendiente_grados", "elevacion_m", "humedad_pct", "departamento", "tipo_suelo", "geologia",
    ]]
    preprocessor = bundle.get("preprocessor")
    model = bundle.get("model")
    columns = bundle.get("columns")
    if preprocessor is None or model is None or list(columns or []) != manifest.get("predictor_order"):
        raise ResultsUnavailable("Falta el modelo o transformador serializado del manifiesto.")
    if list(preprocessor.get_feature_names_out()) != list(columns):
        raise ResultsUnavailable("El transformador no conserva el orden de predictores del manifiesto.")
    try:
        transformed = preprocessor.transform(raw_features)
        probabilities = np.asarray(model.predict_proba(transformed)[:, 1], dtype=float)
        predictions = (probabilities >= 0.5).astype(int)
    except Exception as exc:
        raise ResultsUnavailable("No se pudo aplicar el modelo y transformador verificados a la partición guardada.") from exc
    y_true = evaluation[target].to_numpy(dtype=int)
    calculated = _metrics(y_true, predictions, probabilities)
    _check_stored_metrics(calculated, metrics_report.get("evaluation_metrics", {}))
    matrix = calculated["matriz_confusion_tn_fp_fn_tp"]
    bands = _risk_bands(y_true, probabilities)
    department_rows = _department_summary(evaluation, y_true)
    event_rate = round(100 * int(y_true.sum()) / len(y_true), 2) if len(y_true) else None
    highest = max((row for row in department_rows if row["registros"] >= 20),
                  key=lambda row: row["tasa_evento_pct"], default=None)

    return {
        "verificado": True,
        "origen": {
            "modelo": "Random Forest Classifier",
            "scenario": scenario,
            "dataset_file": expected_filename,
            "dataset_sha256": physical_hash,
            "dataset_logical_sha256": logical_hash,
            "artifact_set_id": manifest["artifact_set_id"],
            "partition_id": manifest["partition_id"],
            "particion": partition.get("splitter"),
            "registros_dataset": int(manifest["records"]),
            "registros_entrenamiento": int(metrics_report["training_records"]),
            "registros_evaluacion": len(evaluation),
            "predictor_order": list(columns),
        },
        "metricas": calculated,
        "matriz_confusion": {"etiquetas": ["Sin evento", "Evento"], "valores": matrix},
        "bandas_riesgo": bands,
        "departamentos": department_rows,
        "resumen": {
            "tasa_evento_evaluacion_pct": event_rate,
            "hallazgo_departamento": (
                f"{highest['departamento']} presenta la mayor tasa observada del evento "
                f"({highest['tasa_evento_pct']:.1f} %, n={highest['registros']})."
                if highest else "No hay departamentos con al menos 20 registros de evaluación para comparar."
            ),
            "alcance": "Dataset sintético; describe la partición de evaluación y no estima riesgo real en campo.",
        },
    }


def build_legacy_results(model: Any, scaler: Any, columns: list[str], dataset_path: Path | str) -> dict[str, Any]:
    """Compatibilidad explícita con develop mientras el PR de preprocesamiento esté pendiente."""
    dataset_path = Path(dataset_path)
    if not dataset_path.is_file():
        raise ResultsUnavailable("El dataset de evaluación no está disponible.")
    try:
        frame = pd.read_csv(dataset_path)
        target = "deslizamiento_ocurrido"
        numeric = ["precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm",
                   "pendiente_grados", "elevacion_m", "humedad_pct"]
        categorical = ["departamento", "tipo_suelo", "geologia"]
        encoded = pd.concat([
            frame[numeric],
            pd.get_dummies(frame[categorical], prefix=categorical, drop_first=True, dtype=int),
        ], axis=1).reindex(columns=list(columns), fill_value=0)
        _, X_eval, _, y_eval = train_test_split(
            encoded, frame[target], test_size=0.2, random_state=42, stratify=frame[target]
        )
        probabilities = np.asarray(model.predict_proba(scaler.transform(X_eval))[:, 1], dtype=float)
        predictions = (probabilities >= 0.5).astype(int)
        truth = y_eval.to_numpy(dtype=int)
        calculated = _metrics(truth, predictions, probabilities)
        bands = _risk_bands(truth, probabilities)
        department_eval = frame.loc[X_eval.index, ["departamento"]].copy()
        department_rows = _department_summary(department_eval, truth)
        matrix = calculated["matriz_confusion_tn_fp_fn_tp"]
        event_rate = round(100 * int(truth.sum()) / len(truth), 2) if len(truth) else None
        return {
            "verificado": False,
            "origen": {
                "modelo": "Random Forest Classifier",
                "scenario": "A (contrato anterior)",
                "dataset_file": dataset_path.name,
                "dataset_sha256": _sha256(dataset_path),
                "artifact_set_id": None,
                "partition_id": "stratified_holdout_seed_42_20pct_legacy",
                "particion": "train_test_split(test_size=0.2, random_state=42, stratify=y)",
                "registros_dataset": len(frame),
                "registros_entrenamiento": len(frame) - len(truth),
                "registros_evaluacion": len(truth),
                "predictor_order": list(columns),
            },
            "metricas": calculated,
            "matriz_confusion": {"etiquetas": ["Sin evento", "Evento"], "valores": matrix},
            "bandas_riesgo": bands,
            "departamentos": department_rows,
            "resumen": {
                "tasa_evento_evaluacion_pct": event_rate,
                "hallazgo_departamento": "Resultados históricos calculados en el contrato anterior.",
                "alcance": "Histórico no verificado por manifiesto; datos sintéticos y holdout legado.",
            },
        }
    except ResultsUnavailable:
        raise
    except Exception as exc:
        raise ResultsUnavailable(f"No se pudieron calcular los resultados históricos: {exc}") from exc
