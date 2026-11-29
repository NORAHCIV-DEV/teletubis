import pandas as pd

from preprocesamiento_datos import clean_dataset


def dataset():
    rows = []
    for i in range(30):
        rows.append({
            "id_registro": i + 1,
            "departamento": "La Paz",
            "tipo_suelo": "Franco",
            "geologia": "Ignea",
            "precipitacion_24h_mm": 5.0 + i,
            "precipitacion_3d_mm": 20.0 + i,
            "precipitacion_7d_mm": 80.0 + i,
            "pendiente_grados": 20.0 + i / 2,
            "elevacion_m": 1000.0 + i * 10,
            "humedad_pct": 40.0 + i,
            "indice_riesgo_deslizamiento": float(i * 3),
            "deslizamiento_ocurrido": i % 2,
        })
    return pd.DataFrame(rows)


def test_clean_dataset_reports_and_repairs_quality_issues():
    raw = dataset()
    raw.loc[0, "precipitacion_24h_mm"] = None
    raw.loc[1, "pendiente_grados"] = 120
    raw.loc[2, "tipo_suelo"] = "  Franco  "
    raw.loc[3, "geologia"] = "ignea"
    raw.loc[4, "humedad_pct"] = 1000
    raw.loc[5, "precipitacion_7d_mm"] = 50_000
    raw = pd.concat([raw, raw.iloc[[6]]], ignore_index=True)

    clean, report = clean_dataset(raw)

    assert clean.isna().sum().sum() == 0
    assert clean["id_registro"].is_unique
    assert clean["pendiente_grados"].between(0, 90).all()
    assert clean["humedad_pct"].between(0, 100).all()
    assert clean["geologia"].eq("Ígnea").all()
    assert report["antes"]["nulos_totales"] == 1
    assert report["antes"]["filas_duplicadas"] == 1
    assert report["despues"]["filas_duplicadas"] == 0
    assert report["despues"]["valores_fuera_de_rango"]["pendiente_grados"] == 0
    assert report["despues"]["valores_fuera_de_rango"]["humedad_pct"] == 0


def test_clean_dataset_rejects_missing_required_columns():
    import pytest

    with pytest.raises(ValueError, match="Faltan columnas requeridas"):
        clean_dataset(pd.DataFrame({"humedad_pct": [10]}))

