import numpy as np
import pandas as pd
import pytest

import evaluacion_algoritmos as ev


def dataset_sintetico(n=240, semilla=0):
    """Dataset pequeño con las mismas columnas del real (incluidas las que causan leakage)."""
    rng = np.random.default_rng(semilla)
    lluvia7 = rng.exponential(120, n)
    pendiente = rng.normal(30, 15, n).clip(0, 90)
    puntaje = lluvia7 / lluvia7.max() * 60 + pendiente / 90 * 40 + rng.normal(0, 10, n)
    return pd.DataFrame({
        "id_registro": range(1, n + 1),
        "departamento": rng.choice(["La Paz", "Oruro", "Potosi"], n),
        "precipitacion_24h_mm": rng.exponential(15, n),
        "precipitacion_3d_mm": rng.exponential(45, n),
        "precipitacion_7d_mm": lluvia7,
        "pendiente_grados": pendiente,
        "elevacion_m": rng.uniform(500, 5000, n),
        "humedad_pct": rng.normal(60, 20, n).clip(0, 100),
        "tipo_suelo": rng.choice(["Franco", "Arcilloso"], n),
        "geologia": rng.choice(["Sedimentaria", "Ignea"], n),
        "score_riesgo_bruto": puntaje,
        "indice_riesgo_deslizamiento": puntaje,
        "deslizamiento_ocurrido": (puntaje > np.median(puntaje)).astype(int),
    })


def test_preparar_excluye_variables_con_leakage():
    X, y = ev.preparar(dataset_sintetico())
    for prohibida in ("id_registro", "score_riesgo_bruto", "indice_riesgo_deslizamiento",
                      ev.TARGET):
        assert prohibida not in X.columns
    assert set(ev.NUMERICAS) <= set(X.columns)
    assert len(X) == len(y)


def test_evaluar_compara_todos_los_modelos_con_los_mismos_pliegues():
    X, y = ev.preparar(dataset_sintetico())
    res = ev.evaluar(X, y, n_splits=3, n_repeats=1)
    assert len(res["cv_resumen"]) == len(ev.NOMBRES)
    pliegues = res["cv_folds"].groupby("modelo")["pliegue"].apply(list)
    assert all(lista == [1, 2, 3] for lista in pliegues)
    for metrica in ev.ORDEN_METRICAS:
        valores = res["cv_folds"][metrica]
        assert valores.between(0, 1).all()
    assert res["mejor"] in set(res["cv_folds"]["modelo"])
    # El modelo de referencia (siempre "No ocurre") nunca detecta un deslizamiento
    ref = res["test"][res["test"]["modelo"] == ev.NOMBRES["referencia"]].iloc[0]
    assert ref["recall"] == 0 and ref["VP"] == 0


def test_evaluacion_es_reproducible():
    X, y = ev.preparar(dataset_sintetico())
    assert ev.verificar_reproducibilidad(X, y, n_splits=3, n_repeats=1)


def test_prueba_t_corregida():
    t, p = ev.prueba_t_corregida([0.02, 0.03, 0.01, 0.04, 0.02], n_train=800, n_test=200)
    assert t > 0 and 0 <= p <= 1
    t, p = ev.prueba_t_corregida([0.0, 0.0, 0.0], n_train=800, n_test=200)
    assert np.isnan(t) and np.isnan(p)


# ---------------- Validación de K-Means ----------------
import validacion_kmeans as vk
from sklearn.datasets import make_blobs


def datos_kmeans(n=400, grupos=4, semilla=0):
    """Grupos bien separados en las 6 variables de K-Means; el grupo 0 tiene más deslizamientos."""
    X, etiqueta = make_blobs(n_samples=n, centers=grupos, n_features=len(vk.FEATURES),
                             cluster_std=0.6, random_state=semilla)
    # Escala física válida incluso con el preprocesamiento integrado.
    normalized = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    df = pd.DataFrame(normalized * [80, 180, 400, 80, 4000, 90]
                      + [1, 10, 30, 5, 600, 5], columns=vk.FEATURES)
    rng = np.random.default_rng(semilla)
    df["deslizamiento_ocurrido"] = (rng.random(n) < np.where(etiqueta == 0, 0.9, 0.2)).astype(int)
    return df


def preparar_kmeans(df):
    limpio = vk._prepare(df)
    return limpio, vk.StandardScaler().fit_transform(limpio)


def test_kmeans_metricas_por_k_reconocen_los_grupos_reales():
    df = datos_kmeans()
    _, X = preparar_kmeans(df)
    t = vk.metricas_por_k(X, ks=range(2, 7)).set_index("k")
    assert t["silhouette"].between(-1, 1).all() and (t["davies_bouldin"] > 0).all()
    assert int(t["silhouette"].idxmax()) == 4          # los datos tienen 4 grupos
    assert int(t["davies_bouldin"].idxmin()) == 4
    assert t["inercia_wcss"].is_monotonic_decreasing    # más grupos, menor inercia


def test_kmeans_estabilidad_y_perfiles():
    df = datos_kmeans()
    limpio, X = preparar_kmeans(df)
    sem = vk.estabilidad_semillas(X, k=4, semillas=range(3))
    assert (sem["ari_vs_semilla_42"] > 0.95).all()      # grupos claros: la semilla no importa
    sub = vk.estabilidad_submuestras(X, ks=[4], repeticiones=3)
    assert sub["ari_vs_modelo_completo"].between(-1, 1).all()
    perf = vk.perfiles(df, limpio, X, k=4)
    assert perf["cantidad"].sum() == len(limpio)
    assert perf["tasa_deslizamiento_pct"].between(0, 100).all()
    assert perf["nombre"].nunique() == 4
    rel = vk.relacion_objetivo(df, limpio, X, k=4)
    assert rel["p_valor"] < 0.05 and 0 <= rel["v_cramer"] <= 1


def test_preprocessing_is_fit_only_on_training():
    X, y = ev.preparar(dataset_sintetico())
    X_train, y_train = X.iloc[:180], y.iloc[:180]
    p = ev.crear_pipeline(ev.construir_modelos()["logistica"])
    p.fit(X_train, y_train)
    fitted = p.named_steps["preprocesamiento"]
    medians = dict(fitted.numeric_medians_)
    means = fitted.scaler_.mean_.copy()
    altered = X.iloc[180:].copy()
    altered["humedad_pct"] = 100
    p.predict_proba(altered)
    assert fitted.numeric_medians_ == medians
    np.testing.assert_array_equal(fitted.scaler_.mean_, means)
    assert list(X.columns) == ev.NUMERICAS + ev.CATEGORICAS


def test_holm_all_pairs():
    np.testing.assert_allclose(ev.holm([.01, .04, .03]), [.03, .06, .06])


def test_saved_folds_do_not_overlap_holdout():
    X, y = ev.preparar(dataset_sintetico())
    res = ev.evaluar(X, y, n_splits=3, n_repeats=1)
    ids = res["indices"]
    assert set(ids["train"]).isdisjoint(ids["test"])
    for fold in ids["folds"]:
        assert set(fold["train"]).isdisjoint(fold["validation"])
        assert set(fold["train"]) | set(fold["validation"]) == set(ids["train"])
    assert len(res["comparacion"]) == 10


def test_kmeans_ignores_target():
    frame = datos_kmeans()
    altered = frame.copy()
    altered["deslizamiento_ocurrido"] = 1 - altered["deslizamiento_ocurrido"]
    pd.testing.assert_frame_equal(vk._prepare(frame), vk._prepare(altered))
