import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from Dataset_10000_Bolivia_Sintetico_B import generate_dataset
from kmeans_service import FEATURES as KMEANS_FEATURES, _prepare
from preprocesamiento_datos import (
    CATEGORICAL_FEATURES, FEATURES, GeoRiskPreprocessor,
    normalize_category, preprocess_file, validate_and_clean_dataset,
)
from train_model import _groups_for_equivalent_records


def dataset(rows=40):
    i = np.arange(rows)
    return pd.DataFrame({
        "id_registro": i + 1,
        "precipitacion_24h_mm": 5 + i % 20,
        "precipitacion_3d_mm": 30 + i % 50,
        "precipitacion_7d_mm": 100 + i % 100,
        "pendiente_grados": 10 + i % 70,
        "elevacion_m": 800 + i * 25,
        "humedad_pct": 20 + i % 80,
        "departamento": np.where(i % 2, "Potosi", "La Paz"),
        "tipo_suelo": np.where(i % 2, "Franco", "Arcilloso"),
        "geologia": np.where(i % 2, "Ignea", "Sedimentaria"),
        "deslizamiento_ocurrido": i % 2,
    })


def test_nulls_and_nonnumeric_become_missing_without_learning_statistics():
    raw = dataset()
    raw["humedad_pct"] = raw["humedad_pct"].astype(object)
    raw["pendiente_grados"] = raw["pendiente_grados"].astype(object)
    raw.loc[0, "humedad_pct"] = None
    raw.loc[1, "pendiente_grados"] = "no-numérico"
    clean, report = validate_and_clean_dataset(raw)
    assert clean["humedad_pct"].isna().sum() == 1
    assert clean["pendiente_grados"].isna().sum() == 1
    assert report["no_numericos_por_columna"]["pendiente_grados"] == 1


def test_infinities_and_out_of_range_values_are_reported_and_excluded_from_fit_values():
    raw = dataset()
    raw["humedad_pct"] = raw["humedad_pct"].astype(object)
    raw["pendiente_grados"] = raw["pendiente_grados"].astype(object)
    raw.loc[0, "humedad_pct"] = np.inf
    raw.loc[1, "pendiente_grados"] = 120
    clean, report = validate_and_clean_dataset(raw)
    assert clean["humedad_pct"].isna().sum() == 1
    assert clean["pendiente_grados"].isna().sum() == 1
    assert report["infinitos_por_columna"]["humedad_pct"] == 1
    assert report["fuera_de_rango_por_columna"]["pendiente_grados"] == 1


@pytest.mark.parametrize("label", [-1, 0.3, 0.5, 0.9, 2, np.nan, np.inf, "texto"])
def test_invalid_binary_labels_are_removed_and_never_imputed(label):
    raw = dataset(40)
    raw["deslizamiento_ocurrido"] = raw["deslizamiento_ocurrido"].astype(object)
    raw.loc[0, "deslizamiento_ocurrido"] = label
    clean, report = validate_and_clean_dataset(raw)
    assert len(clean) == 39
    assert clean["deslizamiento_ocurrido"].isin([0, 1]).all()
    assert report["etiquetas_invalidas_excluidas"] == 1


def test_ids_invalid_and_conflicting_ids_are_excluded_and_reported():
    raw = dataset(40)
    raw["id_registro"] = raw["id_registro"].astype(object)
    raw.loc[0, "id_registro"] = 0
    raw.loc[1, "id_registro"] = 5
    raw.loc[2, "id_registro"] = 5
    # Keep the duplicated IDs different and make the labels contradictory.
    raw.loc[1, "deslizamiento_ocurrido"] = 0
    raw.loc[2, "deslizamiento_ocurrido"] = 1
    clean, report = validate_and_clean_dataset(raw)
    assert 5 not in clean["id_registro"].values
    assert report["ids_invalidos_eliminados"] == 1
    assert report["ids_repetidos_excluidos"] == 1
    assert report["ids_con_etiquetas_contradictorias"] == ["5"]


def test_exact_duplicates_checked_with_or_without_identifier():
    raw = pd.concat([dataset(40), dataset(40).iloc[[0]]], ignore_index=True)
    _, report = validate_and_clean_dataset(raw)
    assert report["duplicados_exactos_eliminados"] == 1
    no_id = raw.drop(columns="id_registro")
    clean, report_no_id = validate_and_clean_dataset(no_id)
    assert report_no_id["duplicados_exactos_eliminados"] == 1
    assert len(clean) == 40


def test_category_normalization_handles_case_accents_aliases_and_spaces():
    assert normalize_category("  POTOSÍ ", "departamento") == "Potosi"
    assert normalize_category("IGNEA", "geologia") == "Ígnea"
    assert normalize_category("metamorfica", "geologia") == "Metamórfica"
    assert normalize_category("suelo arenoso", "tipo_suelo") == "Arenoso"


def test_unknown_and_empty_categories_are_missing_for_train_imputation():
    raw = dataset(40)
    raw.loc[0, "tipo_suelo"] = ""
    raw.loc[1, "geologia"] = "categoría nueva"
    clean, report = validate_and_clean_dataset(raw)
    assert clean.loc[0, "tipo_suelo"] is np.nan or pd.isna(clean.loc[0, "tipo_suelo"])
    assert pd.isna(clean.loc[1, "geologia"])
    assert report["categorias_desconocidas_convertidas_a_faltantes"]["geologia"] == 1
    with pytest.raises(ValueError, match="No hay categorías válidas"):
        GeoRiskPreprocessor().fit(dataset().drop(columns="id_registro").assign(tipo_suelo="??")[FEATURES])


def test_missing_required_columns_are_rejected():
    with pytest.raises(ValueError, match="Faltan columnas requeridas"):
        validate_and_clean_dataset(pd.DataFrame({"humedad_pct": [10]}))


def test_incoherent_rain_is_counted_and_scenario_b_is_coherent():
    raw = dataset(40)
    raw.loc[0, "precipitacion_24h_mm"] = 50
    raw.loc[0, "precipitacion_3d_mm"] = 30
    _, report = validate_and_clean_dataset(raw)
    assert report["coherencia_precipitaciones_antes"]["filas_incoherentes"] == 1
    generated = generate_dataset(300)
    assert (generated.precipitacion_24h_mm <= generated.precipitacion_3d_mm).all()
    assert (generated.precipitacion_3d_mm <= generated.precipitacion_7d_mm).all()


def test_plausible_rainfall_extremes_are_preserved_by_default():
    raw = dataset(40)
    raw.loc[0, ["precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm"]] = [10, 100, 800]
    clean, report = validate_and_clean_dataset(raw)
    assert clean.loc[0, "precipitacion_7d_mm"] == 800
    assert report["eventos_extremos_plausibles"]["preservados_por_integridad"] is True
    fitted = GeoRiskPreprocessor(winsorize=False).fit(clean[FEATURES])
    assert np.isfinite(fitted.transform(clean[FEATURES])).all()


def test_exact_predictor_groups_cannot_split_between_partitions():
    x = dataset(40)[FEATURES]
    x.loc[1, FEATURES] = x.loc[0, FEATURES]
    groups = _groups_for_equivalent_records(x)
    assert groups[0] == groups[1]


def test_evaluation_changes_do_not_change_train_fitted_statistics():
    data = dataset(40)
    train, evaluation = data.iloc[:30][FEATURES], data.iloc[30:][FEATURES]
    transformer = GeoRiskPreprocessor(winsorize=True).fit(train)
    medians = transformer.numeric_medians_.copy()
    bounds = transformer.quantile_bounds_.copy()
    scaler_mean = transformer.scaler_.mean_.copy()
    perturbed = evaluation.copy()
    perturbed.loc[:, "precipitacion_7d_mm"] = 29_000
    transformer.transform(perturbed)
    assert transformer.numeric_medians_ == medians
    assert transformer.quantile_bounds_ == bounds
    np.testing.assert_array_equal(transformer.scaler_.mean_, scaler_mean)


def test_transform_uses_saved_fit_state_and_joblib_roundtrip(tmp_path):
    data = dataset(40)[FEATURES]
    fitted = GeoRiskPreprocessor().fit(data.iloc[:30])
    expected = fitted.transform(data.iloc[30:])
    path = tmp_path / "transformer.joblib"
    joblib.dump(fitted, path)
    restored = joblib.load(path)
    np.testing.assert_allclose(restored.transform(data.iloc[30:]), expected)


def test_inference_rejects_unknown_categories():
    data = dataset(40)[FEATURES]
    transformer = GeoRiskPreprocessor().fit(data)
    request = data.iloc[[0]].copy()
    request["departamento"] = "Desconocido"
    with pytest.raises(ValueError, match="Categoría no reconocida"):
        transformer.transform(request)


def test_kmeans_works_without_target_or_identifier():
    raw = dataset(40).drop(columns=["deslizamiento_ocurrido", "id_registro"])
    raw.loc[0, "humedad_pct"] = np.nan
    ready = _prepare(raw)
    assert list(ready.columns) == KMEANS_FEATURES
    assert ready.isna().sum().sum() == 0


def test_scenario_b_generation_is_reproducible():
    pd.testing.assert_frame_equal(generate_dataset(100, seed=11), generate_dataset(100, seed=11))


def test_quality_report_records_distinct_outliers_and_affected_rows():
    raw = dataset(40)
    raw.loc[0, "precipitacion_7d_mm"] = 800
    _, report = validate_and_clean_dataset(raw)
    iqr = report["atipicos_iqr_antes"]
    assert "valores_atipicos_detectados" in iqr and "filas_afectadas" in iqr
    assert report["dataset_sha256"]


def test_preprocess_file_writes_b_scenario_and_dataset_hash(tmp_path):
    from Dataset_10000_Bolivia_Sintetico_B import write_dataset
    write_dataset(tmp_path, n_records=40, seed=11)
    source = tmp_path / "Dataset_10000_Bolivia_Sintetico_B.csv"
    report = preprocess_file(source, tmp_path / "clean.csv", tmp_path / "quality.json", scenario="B")
    saved = json.loads((tmp_path / "quality.json").read_text(encoding="utf-8"))
    assert report["scenario"] == saved["scenario"] == "B"
    assert saved["dataset_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
