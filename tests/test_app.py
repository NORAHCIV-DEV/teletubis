import json
import shutil

import pytest
try:
    from fastapi.testclient import TestClient
except RuntimeError as exc:  # El stack actual de CI queda fijado por requirements.txt.
    if "httpx2" in str(exc):
        pytest.skip("Este entorno usa Starlette 1.x sin httpx2; CI instala el stack fijado.", allow_module_level=True)
    raise

from Dataset_10000_Bolivia_Sintetico_B import write_dataset
from app import ArtifactCompatibilityError, create_app
from kmeans_service import train as train_kmeans
from train_model import entrenar_y_guardar


@pytest.fixture
def api_bundle(tmp_path):
    write_dataset(tmp_path, n_records=200, seed=42)
    artifacts = tmp_path / "model"
    entrenar_y_guardar(tmp_path / "Dataset_10000_Bolivia_Sintetico_B.csv", artifacts, scenario="B")
    train_kmeans(tmp_path / "Dataset_10000_Bolivia_Sintetico_B.csv", artifacts / "artifacts",
                 k_min=4, k_max=4, target_k=4, scenario="B")
    return artifacts


def valid_payload():
    return {
        "precipitacion_24h_mm": 10,
        "precipitacion_3d_mm": 35,
        "precipitacion_7d_mm": 100,
        "pendiente_grados": 30,
        "elevacion_m": 2500,
        "humedad_pct": 60,
        "departamento": "La Paz",
        "tipo_suelo": "Arcilloso",
        "geologia": "Sedimentaria",
    }


def test_http_prediction_validations_and_json(api_bundle):
    with TestClient(create_app(api_bundle)) as client:
        response = client.post("/predecir", json=valid_payload())
        assert response.status_code == 200
        body = response.json()
        assert 0 <= body["probabilidad"] <= 1
        assert 0 <= body["porcentaje"] <= 100
        assert body["nivel_riesgo"] in {"Bajo", "Moderado", "Alto", "Muy Alto"}
        expected = ("Bajo" if body["porcentaje"] < 25 else
                    "Moderado" if body["porcentaje"] < 50 else
                    "Alto" if body["porcentaje"] < 75 else "Muy Alto")
        assert body["nivel_riesgo"] == expected
        assert isinstance(body["acciones"], list)

        unknown = valid_payload() | {"departamento": "Departamento inventado"}
        assert client.post("/predecir", json=unknown).status_code == 422
        incoherent = valid_payload() | {"precipitacion_24h_mm": 80}
        assert client.post("/predecir", json=incoherent).status_code == 422
        out_of_range = valid_payload() | {"humedad_pct": 101}
        assert client.post("/predecir", json=out_of_range).status_code == 422
        missing = valid_payload()
        missing.pop("elevacion_m")
        assert client.post("/predecir", json=missing).status_code == 422
        assert client.post("/predecir", json={}).status_code == 422


def test_http_info_preserves_contract_and_verified_provenance(api_bundle):
    with TestClient(create_app(api_bundle)) as client:
        response = client.get("/info")
        assert response.status_code == 200
        info = response.json()
        assert {"modelo", "n_estimators", "accuracy", "f1_macro", "version",
                "dataset_size", "evaluado_en"}.issubset(info)
        assert info["scenario"] == "B"
        assert len(info["dataset_sha256"]) == 64
        assert len(info["dataset_logical_sha256"]) == 64
        assert info["dataset_size"] == 200
        metrics = json.loads((api_bundle / "metricas_evaluacion.json").read_text(encoding="utf-8"))
        assert info["accuracy"] == round(metrics["evaluation_metrics"]["accuracy"], 4)
        assert info["f1_macro"] == round(metrics["evaluation_metrics"]["f1_macro"], 4)


def test_http_segmentation_available_and_missing_is_controlled(api_bundle, tmp_path):
    with TestClient(create_app(api_bundle)) as client:
        response = client.get("/segmentacion")
        assert response.status_code == 200
        assert response.json()["scenario"] == "B"
        assert client.post("/predecir", json=valid_payload()).json()["segmentacion"] is not None

    without_kmeans = tmp_path / "no-kmeans"
    shutil.copytree(api_bundle, without_kmeans, ignore=shutil.ignore_patterns("artifacts"))
    with TestClient(create_app(without_kmeans)) as client:
        assert client.get("/segmentacion").status_code == 503
        assert client.post("/predecir", json=valid_payload()).status_code == 200


def test_startup_rejects_missing_or_incompatible_manifests(api_bundle, tmp_path):
    missing = tmp_path / "missing-manifest"
    shutil.copytree(api_bundle, missing)
    (missing / "manifiesto_entrenamiento.json").unlink()
    with pytest.raises(ArtifactCompatibilityError, match="Faltan artefactos"):
        with TestClient(create_app(missing)):
            pass

    incompatible = tmp_path / "incompatible"
    shutil.copytree(api_bundle, incompatible)
    with (incompatible / "modelo_deslizamientos.joblib").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ArtifactCompatibilityError, match="Hash incorrecto"):
        with TestClient(create_app(incompatible)):
            pass

    stale_metrics = tmp_path / "stale-metrics"
    shutil.copytree(api_bundle, stale_metrics)
    with (stale_metrics / "metricas_evaluacion.json").open("a", encoding="utf-8") as handle:
        handle.write(" ")
    with pytest.raises(ArtifactCompatibilityError, match="modificada o está obsoleta"):
        with TestClient(create_app(stale_metrics)):
            pass


def test_http_results_match_active_scenario_b_bundle(api_bundle, tmp_path):
    with TestClient(create_app(api_bundle, dataset_dir=tmp_path)) as client:
        info = client.get("/info")
        response = client.get("/resultados")
        assert info.status_code == response.status_code == 200
        results = response.json()
        origin = results["origen"]
        assert results["verificado"] is True
        assert origin["artifact_set_id"] == info.json()["artifact_set_id"]
        assert origin["partition_id"] == info.json()["partition_id"]
        assert origin["dataset_sha256"] == info.json()["dataset_sha256"]
        assert results["metricas"]["accuracy"] == info.json()["accuracy"]
        assert round(results["metricas"]["f1_macro"], 4) == info.json()["f1_macro"]
        assert results["matriz_confusion"]["valores"] == results["metricas"]["matriz_confusion_tn_fp_fn_tp"]


def test_http_rejects_mixed_segmentation_scenario(api_bundle):
    path = api_bundle / "artifacts" / "kmeans_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["scenario"] = "A"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with TestClient(create_app(api_bundle)) as client:
        assert client.get("/segmentacion").status_code == 503
        response = client.post("/predecir", json=valid_payload())
        assert response.status_code == 200
        assert response.json()["segmentacion"] is None


def test_http_rejects_mixed_segmentation_dataset(api_bundle):
    path = api_bundle / "artifacts" / "kmeans_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["dataset_logical_sha256"] = "0" * 64
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with TestClient(create_app(api_bundle)) as client:
        assert client.get("/segmentacion").status_code == 503


def test_lifespan_clears_artifacts_after_exception(api_bundle):
    app = create_app(api_bundle)
    with pytest.raises(RuntimeError, match="forced shutdown"):
        with TestClient(app):
            assert app.state.bundle is not None
            assert app.state.segmenter is not None
            raise RuntimeError("forced shutdown")
    assert app.state.bundle is None
    assert app.state.segmenter is None
