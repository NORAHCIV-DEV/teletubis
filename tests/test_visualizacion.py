import numpy as np
import pandas as pd
import pytest
import hashlib
import sys
import types
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler

from visualizacion import (
    ResultsUnavailable,
    _logical_csv_sha256,
    _metrics,
    _risk_bands,
    build_legacy_results,
    build_verified_results,
    register_results_endpoint,
)


def _legacy_fixture(tmp_path):
    rng = np.random.default_rng(42)
    count = 100
    frame = pd.DataFrame({
        "precipitacion_24h_mm": rng.uniform(0, 50, count),
        "precipitacion_3d_mm": rng.uniform(50, 140, count),
        "precipitacion_7d_mm": rng.uniform(150, 300, count),
        "pendiente_grados": rng.uniform(5, 45, count),
        "elevacion_m": rng.uniform(1000, 4000, count),
        "humedad_pct": rng.uniform(20, 95, count),
        "departamento": np.resize(["La Paz", "Oruro", "Tarija"], count),
        "tipo_suelo": np.resize(["Arcilloso", "Arenoso"], count),
        "geologia": np.resize(["Sedimentaria", "Ígnea"], count),
        "deslizamiento_ocurrido": np.resize([0, 1], count),
    })
    numeric = ["precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm",
               "pendiente_grados", "elevacion_m", "humedad_pct"]
    categorical = ["departamento", "tipo_suelo", "geologia"]
    encoded = pd.concat([
        frame[numeric], pd.get_dummies(frame[categorical], prefix=categorical, drop_first=True, dtype=int)
    ], axis=1)
    columns = encoded.columns.tolist()
    scaler = StandardScaler().fit(encoded)
    model = DummyClassifier(strategy="prior").fit(scaler.transform(encoded), frame["deslizamiento_ocurrido"])
    path = tmp_path / "Dataset_10000_Bolivia_Sintetico.csv"
    frame.to_csv(path, index=False)
    return model, scaler, columns, path


def test_legacy_results_use_same_holdout_and_include_business_views(tmp_path):
    model, scaler, columns, path = _legacy_fixture(tmp_path)
    result = build_legacy_results(model, scaler, columns, path)

    assert result["verificado"] is False
    assert result["origen"]["registros_evaluacion"] == 20
    assert result["metricas"]["registros_evaluados"] == 20
    assert result["matriz_confusion"]["valores"] == result["metricas"]["matriz_confusion_tn_fp_fn_tp"]
    assert [band["nivel"] for band in result["bandas_riesgo"]] == ["Bajo", "Moderado", "Alto", "Muy Alto"]
    assert sum(band["registros"] for band in result["bandas_riesgo"]) == 20
    assert all(row["registros"] > 0 for row in result["departamentos"])
    assert "sintéticos" in result["resumen"]["alcance"]


def test_legacy_results_fail_when_dataset_is_missing(tmp_path):
    model, scaler, columns, _ = _legacy_fixture(tmp_path)

    with pytest.raises(ResultsUnavailable, match="no está disponible"):
        build_legacy_results(model, scaler, columns, tmp_path / "missing.csv")


def test_legacy_http_endpoint_reuses_cache_and_rejects_new_bundle(tmp_path):
    model, scaler, columns, _ = _legacy_fixture(tmp_path)
    application = FastAPI()
    register_results_endpoint(
        application, data_root=tmp_path, legacy_model=model,
        legacy_scaler=scaler, legacy_columns=columns,
    )
    with TestClient(application) as client:
        first = client.get("/resultados")
        second = client.get("/resultados")
        assert first.status_code == second.status_code == 200
        assert first.json() == second.json()
        (tmp_path / "manifiesto_entrenamiento.json").write_text("{}", encoding="utf-8")
        assert client.get("/resultados").status_code == 503


class _TinyPreprocessor:
    names = [
        "precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm",
        "pendiente_grados", "elevacion_m", "humedad_pct", "departamento", "tipo_suelo", "geologia",
    ]

    def get_feature_names_out(self):
        return self.names

    def transform(self, frame):
        return frame[["precipitacion_24h_mm"]].to_numpy(dtype=float) / 100


class _TinyModel:
    def predict_proba(self, values):
        probability = np.asarray(values[:, 0], dtype=float)
        return np.column_stack([1 - probability, probability])


def test_verified_results_follow_saved_evaluation_ids_and_hashes(tmp_path, monkeypatch):
    frame = pd.DataFrame({
        "id_registro": range(1, 9),
        "precipitacion_24h_mm": [10, 60, 30, 80, 5, 9, 12, 15],
        "precipitacion_3d_mm": [20, 70, 40, 90, 15, 19, 22, 25],
        "precipitacion_7d_mm": [40, 90, 60, 110, 35, 39, 42, 45],
        "pendiente_grados": [10] * 8, "elevacion_m": [2000] * 8,
        "humedad_pct": [50] * 8, "departamento": ["La Paz", "Oruro"] * 4,
        "tipo_suelo": ["Arcilloso"] * 8, "geologia": ["Metamórfica"] * 8,
        "deslizamiento_ocurrido": [0, 1, 0, 1, 0, 0, 1, 1],
    })
    path = tmp_path / "Dataset_10000_Bolivia_Sintetico_B.csv"
    frame.to_csv(path, index=False)
    mock_preprocessing = types.ModuleType("preprocesamiento_datos")
    mock_preprocessing.validate_and_clean_dataset = lambda raw, **kwargs: (raw.reset_index(drop=True), {})
    monkeypatch.setitem(sys.modules, "preprocesamiento_datos", mock_preprocessing)

    eval_ids = [4, 1, 2, 3]
    eval_frame = frame.set_index("id_registro").loc[eval_ids]
    y_true = eval_frame["deslizamiento_ocurrido"].to_numpy()
    probs = eval_frame["precipitacion_24h_mm"].to_numpy(dtype=float) / 100
    pred = (probs >= .5).astype(int)
    saved_metrics = _metrics(y_true, pred, probs)
    artifact_id = "bundle-test"
    partition = {
        "artifact_set_id": artifact_id, "partition_id": "saved-fold-0",
        "splitter": "StratifiedGroupKFold", "train_ids": [5, 6, 7, 8],
        "evaluation_ids": eval_ids,
    }
    metrics_report = {
        "artifact_set_id": artifact_id, "partition_id": "saved-fold-0", "scenario": "B",
        "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dataset_logical_sha256": _logical_csv_sha256(path),
        "evaluation_records": len(eval_ids), "training_records": 4,
        "evaluation_metrics": saved_metrics,
    }
    manifest = {
        "artifact_set_id": artifact_id, "partition_id": "saved-fold-0", "scenario": "B",
        "dataset_file": path.name, "dataset_sha256": metrics_report["dataset_sha256"],
        "dataset_logical_sha256": metrics_report["dataset_logical_sha256"],
        "records": 8, "predictor_order": _TinyPreprocessor.names,
    }
    bundle = {
        "manifest": manifest, "metrics": metrics_report, "partition": partition,
        "preprocessor": _TinyPreprocessor(), "model": _TinyModel(),
        "columns": _TinyPreprocessor.names,
    }
    result = build_verified_results(bundle, path)

    assert result["verificado"] is True
    assert result["origen"]["partition_id"] == "saved-fold-0"
    assert result["origen"]["registros_evaluacion"] == 4
    assert result["metricas"]["accuracy"] == 1.0
    assert result["matriz_confusion"]["valores"] == [[2, 0], [0, 2]]
    assert sum(row["registros"] for row in result["bandas_riesgo"]) == 4

    application = FastAPI()
    application.state.bundle = bundle
    register_results_endpoint(application, data_root=tmp_path)
    with TestClient(application) as client:
        response = client.get("/resultados")
        assert response.status_code == 200
        assert response.json() == result


def test_empty_risk_bands_have_null_rates():
    bands = _risk_bands(np.array([0, 1]), np.array([.1, .2]))
    assert [band["registros"] for band in bands] == [2, 0, 0, 0]
    assert [band["tasa_evento_pct"] for band in bands] == [50.0, None, None, None]
