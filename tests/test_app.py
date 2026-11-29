import importlib

import pandas as pd
import pytest
from fastapi import HTTPException

from train_model import entrenar_y_guardar


def _data(rows=100):
    records = []
    for i in range(rows):
        high = i % 2 == 1
        records.append({
            "id_registro": i + 1,
            "precipitacion_24h_mm": (15 if high else 5) + i % 4,
            "precipitacion_3d_mm": (45 if high else 20) + i % 8,
            "precipitacion_7d_mm": (120 if high else 80) + i % 15,
            "pendiente_grados": (45 if high else 10) + i % 12,
            "elevacion_m": (3000 if high else 1000) + i,
            "humedad_pct": (80 if high else 35) + i % 7,
            "departamento": "La Paz" if high else "Cochabamba",
            "tipo_suelo": "Arcilloso" if high else "Franco",
            "geologia": "Sedimentaria" if high else "Ígnea",
            "deslizamiento_ocurrido": int(high),
        })
    return pd.DataFrame(records)


class SegmenterStub:
    metadata = {"label_dependency": False, "features": [
        "precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm",
        "pendiente_grados", "elevacion_m", "humedad_pct",
    ]}

    def predict(self, values):
        return {"segmento": "prueba"}


def test_api_prediction_info_and_segmentation_contract(monkeypatch, tmp_path):
    dataset = tmp_path / "Dataset_10000_Bolivia_Sintetico_B.csv"
    frame = _data()
    frame.to_csv(dataset, index=False)
    artifacts = tmp_path / "artifacts"
    entrenar_y_guardar(dataset, artifacts)
    monkeypatch.setenv("GEORISK_ARTIFACT_DIR", str(artifacts))
    import app
    app = importlib.reload(app)
    app.segmenter = SegmenterStub()

    payload = frame.iloc[0].drop(labels=["id_registro", "deslizamiento_ocurrido"]).to_dict()
    assert app.predecir_riesgo(app.DatosIngreso(**payload))["porcentaje"] >= 0
    assert app.info_modelo()["scenario"] == "B"
    assert app.info_segmentacion()["label_dependency"] is False

    incoherent = payload | {"precipitacion_24h_mm": 90}
    with pytest.raises(HTTPException) as error:
        app.predecir_riesgo(app.DatosIngreso(**incoherent))
    assert error.value.status_code == 422
    unknown = payload | {"departamento": "Departamento desconocido"}
    with pytest.raises(HTTPException) as error:
        app.predecir_riesgo(app.DatosIngreso(**unknown))
    assert error.value.status_code == 422
