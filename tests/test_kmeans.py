import pandas as pd
import pytest
from kmeans_service import FEATURES, Segmenter, train


def sample(rows=60):
    records = []
    for i in range(rows):
        high = i >= rows // 2
        records.append({"precipitacion_24h_mm": (80 if high else 5) + i % 5,
                        "precipitacion_3d_mm": (180 if high else 20) + i % 7,
                        "precipitacion_7d_mm": (350 if high else 40) + i % 9,
                        "pendiente_grados": (50 if high else 10) + i % 4,
                        "elevacion_m": (3000 if high else 1000) + i,
                        "humedad_pct": (90 if high else 30) + i % 3,
                        "indice_riesgo_deslizamiento": 90 if high else 10,
                        "deslizamiento_ocurrido": int(high)})
    return pd.DataFrame(records)


def test_train_persists_and_predicts(tmp_path):
    dataset = tmp_path / "data.csv"
    sample().to_csv(dataset, index=False)
    metadata = train(dataset, tmp_path / "artifacts", k_max=4, target_k=4, scenario="A")
    assert metadata["selected_k"] == 4
    assert len(metadata["segments"]) == 4
    assert metadata["silhouette"] > 0
    assert sum(s["cantidad"] for s in metadata["segments"]) == 60
    assert len({s["nombre"] for s in metadata["segments"]}) == 4
    assert all(s["diferenciador"] for s in metadata["segments"])
    assert len(metadata["feature_details"]) == len(FEATURES)
    segment = Segmenter(tmp_path / "artifacts").predict(sample(1).iloc[0][FEATURES].to_dict())
    assert segment["segmento"]


def test_train_does_not_require_target_labels(tmp_path):
    dataset = tmp_path / "without-label.csv"
    sample().drop(columns=["deslizamiento_ocurrido", "indice_riesgo_deslizamiento"]).to_csv(dataset, index=False)
    metadata = train(dataset, tmp_path / "unsupervised", k_min=4, k_max=4, target_k=4, scenario="A")
    assert metadata["label_dependency"] is False
    assert metadata["records"] == 60


def test_rejects_missing_columns(tmp_path):
    dataset = tmp_path / "bad.csv"
    pd.DataFrame({"humedad_pct": range(20)}).to_csv(dataset, index=False)
    with pytest.raises(ValueError, match="Faltan columnas"):
        train(dataset, tmp_path / "artifacts", scenario="A")


def test_rejects_insufficient_data(tmp_path):
    dataset = tmp_path / "small.csv"
    sample(5).to_csv(dataset, index=False)
    with pytest.raises(ValueError, match="al menos 10"):
        train(dataset, tmp_path / "artifacts", scenario="A")
