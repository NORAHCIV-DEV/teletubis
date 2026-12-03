"""Pruebas del aporte del Integrante 4: comparación de clasificadores y validación de K-Means."""
import numpy as np
from pathlib import Path
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

import evaluacion_algoritmos as ev
import validacion_kmeans as vk
from Dataset_10000_Bolivia_Sintetico_B import generate_dataset as generar_b
from preprocesamiento_datos import FEATURES, GeoRiskPreprocessor


def dataset_sintetico(n=300, semilla=0):
    """Dataset pequeño con las mismas columnas del real (incluidas las que causan fuga)."""
    rng = np.random.default_rng(semilla)
    lluvia7 = rng.exponential(120, n)
    pendiente = rng.normal(30, 15, n).clip(0, 90)
    puntaje = lluvia7 / lluvia7.max() * 60 + pendiente / 90 * 40 + rng.normal(0, 10, n)
    return pd.DataFrame({
        "id_registro": range(1, n + 1),
        "departamento": rng.choice(["La Paz", "Oruro", "Potosi", "Tarija"], n),
        "precipitacion_24h_mm": rng.exponential(15, n),
        "precipitacion_3d_mm": rng.exponential(45, n),
        "precipitacion_7d_mm": lluvia7,
        "pendiente_grados": pendiente,
        "elevacion_m": rng.uniform(500, 5000, n),
        "humedad_pct": rng.normal(60, 20, n).clip(0, 100),
        "tipo_suelo": rng.choice(["Franco", "Arcilloso", "Arenoso"], n),
        "geologia": rng.choice(["Sedimentaria", "Ígnea", "Metamórfica"], n),
        "score_riesgo_bruto": puntaje,
        "indice_riesgo_deslizamiento": puntaje.clip(0, 100),
        "deslizamiento_ocurrido": (puntaje > np.median(puntaje)).astype(int),
    })


# ---------------------------------------------------------------- clasificadores
def test_predictores_excluyen_variables_prohibidas():
    X, y = ev.preparar(dataset_sintetico())
    assert list(X.columns) == FEATURES
    assert not set(ev.PROHIBIDAS) & set(X.columns)
    assert len(X) == len(y)


def test_preprocesamiento_se_ajusta_solo_con_entrenamiento():
    X, y = ev.preparar(dataset_sintetico())
    X_tr, X_te, y_tr = X.iloc[:200], X.iloc[200:].copy(), y.iloc[:200]
    pipe = ev.crear_pipeline(ev.construir_modelos()["logistica"]).fit(X_tr, y_tr)
    aprendido = pipe.named_steps["preprocesamiento"]
    # Cochabamba pertenece al contrato, pero no está en la muestra de entrenamiento.
    # La categoría no necesita observarse en el holdout para definir la columna.
    columna = list(aprendido.get_feature_names_out()).index("departamento_Cochabamba")
    assert aprendido.scaler_.mean_[columna] == 0
    X_te.loc[:, "departamento"] = "Cochabamba"
    assert (aprendido.transform(X_te)[:, columna] == 1).all()
    solo_train = GeoRiskPreprocessor().fit(X_tr)
    # Los parámetros aprendidos coinciden con un ajuste SOLO sobre entrenamiento...
    assert aprendido.numeric_medians_ == solo_train.numeric_medians_
    np.testing.assert_allclose(aprendido.scaler_.mean_, solo_train.scaler_.mean_)
    # ...y difieren de un ajuste con todos los datos (la prueba no participó)
    todo = GeoRiskPreprocessor().fit(X)
    assert aprendido.numeric_medians_ != todo.numeric_medians_
    # Alterar el conjunto de evaluación no cambia nada de lo aprendido
    antes = aprendido.scaler_.mean_.copy()
    X_te[["precipitacion_7d_mm", "elevacion_m"]] *= 3
    pipe.predict(X_te)
    np.testing.assert_array_equal(aprendido.scaler_.mean_, antes)


def test_evaluar_usa_los_mismos_pliegues_y_metricas_validas():
    X, y = ev.preparar(dataset_sintetico())
    res = ev.evaluar(X, y, n_splits=3, n_repeats=1)
    assert len(res["cv_resumen"]) == len(ev.NOMBRES)
    pliegues = res["cv_folds"].groupby("modelo")["pliegue"].apply(list)
    assert all(lista == [1, 2, 3] for lista in pliegues)
    for metrica in ev.ORDEN_METRICAS:
        valores = res["cv_folds"][metrica]
        assert valores.between(-1, 1).all() if metrica == "mcc" else valores.between(0, 1).all()
    ref = res["test"][res["test"]["modelo"] == ev.NOMBRES["referencia"]].iloc[0]
    assert ref["recall"] == 0 and ref["VP"] == 0 and ref["mcc"] == 0
    # El mejor se elige con la validación cruzada, no con la prueba
    medias = res["cv_folds"].groupby("modelo")["f1_macro"].mean()
    assert res["mejor"] == medias.idxmax()
    assert {"p_holm", "ic95_inf", "ic95_sup"} <= set(res["comparacion"].columns)
    assert all(v < t for t, v in zip(res["particion"]["n_entrenamiento_por_pliegue"],
                                     res["particion"]["n_validacion_por_pliegue"]))
    pares = res["todos_los_pares"][["modelo_a", "modelo_b"]]
    assert len(set(map(frozenset, pares.itertuples(index=False, name=None)))) == 10
    assert "smote" not in ev.crear_pipeline(ev.construir_modelos()["referencia"]).named_steps


def test_evaluacion_es_reproducible():
    X, y = ev.preparar(dataset_sintetico())
    assert ev.verificar_reproducibilidad(X, y, n_splits=3, n_repeats=1)


def test_prueba_t_corregida_formula_e_intervalo():
    dif = np.array([0.02, 0.03, 0.01, 0.04, 0.02])
    r = ev.prueba_t_corregida(dif, n_train=800, n_test=200)
    ee = np.sqrt((1 / 5 + 200 / 800) * dif.var(ddof=1))
    assert r["t"] == pytest.approx(dif.mean() / ee)
    assert r["gl"] == 4 and 0 <= r["p"] <= 1
    assert r["ic_inf"] < dif.mean() < r["ic_sup"]
    n_train, n_val = np.array([798, 802, 800, 799, 801]), np.array([202, 198, 200, 201, 199])
    r_variable = ev.prueba_t_corregida(dif, n_train=n_train, n_test=n_val)
    assert r_variable["ee"] == pytest.approx(np.sqrt((1 / 5 + np.mean(n_val / n_train)) * dif.var(ddof=1)))
    assert np.isnan(ev.prueba_t_corregida(np.zeros(3), 800, 200)["p"])


def test_holm_y_texto_de_p():
    ajustado = ev.holm([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(ajustado, [0.03, 0.06, 0.06, 0.02])
    assert (ajustado >= np.array([0.01, 0.04, 0.03, 0.005])).all()
    np.testing.assert_allclose(ev.holm([0.01, float("nan"), 0.03]), [0.03, float("nan"), 0.06])
    assert ev.texto_p(1e-20) == "< 0,001"
    assert ev.texto_p(0.0123) == "0,012"


def test_compatible_con_escenario_b():
    crudo = generar_b(n_records=400, seed=7)
    assert not ((crudo["precipitacion_24h_mm"] > crudo["precipitacion_3d_mm"])
                | (crudo["precipitacion_3d_mm"] > crudo["precipitacion_7d_mm"])).any()
    X, y = ev.preparar(crudo, "B")
    res = ev.evaluar(X, y, n_splits=3, n_repeats=1)
    assert res["test"]["f1_macro"].between(0, 1).all()
    assert ev.ESCENARIOS["B"]["esperado"]["incoherentes"] == 0


# ---------------------------------------------------------------- K-Means
def datos_kmeans(n=400, grupos=4, semilla=0):
    """Grupos bien separados en las 6 variables de K-Means; el grupo 0 tiene más deslizamientos."""
    centros = np.array([[20, 60, 150, 20, 1000, 30], [60, 150, 400, 45, 2500, 55],
                        [100, 250, 700, 65, 4000, 80], [10, 30, 900, 35, 3000, 20]], dtype=float)
    X, etiqueta = make_blobs(n_samples=n, centers=centros[:grupos], cluster_std=2.0,
                             random_state=semilla)
    df = pd.DataFrame(X.clip(min=0), columns=vk.FEATURES)
    rng = np.random.default_rng(semilla)
    df["deslizamiento_ocurrido"] = (rng.random(n) < np.where(etiqueta == 0, 0.9, 0.2)).astype(int)
    return df


def preparar_kmeans(df):
    limpio = vk._prepare(df)
    return limpio, vk.StandardScaler().fit_transform(limpio)


def test_kmeans_metricas_por_k_reconocen_los_grupos_reales():
    _, X = preparar_kmeans(datos_kmeans())
    t = vk.metricas_por_k(X, ks=range(2, 7)).set_index("k")
    assert t["silhouette"].between(-1, 1).all() and (t["davies_bouldin"] > 0).all()
    assert int(t["silhouette"].idxmax()) == 4          # los datos tienen 4 grupos
    assert int(t["calinski_harabasz"].idxmax()) == 4
    assert t["inercia_wcss"].is_monotonic_decreasing
    assert (t["tamano_grupo_menor_pct"] > 0).all()


def test_kmeans_estabilidad_perfiles_e_independencia_del_objetivo():
    df = datos_kmeans()
    limpio, X = preparar_kmeans(df)
    assert "deslizamiento_ocurrido" not in limpio.columns   # la etiqueta no entra al ajuste
    sem = vk.estabilidad_semillas(X, k=4, semillas=range(3))
    assert (sem["ari_vs_semilla_42"] > 0.95).all()
    sub = vk.estabilidad_submuestras(limpio, ks=[4], repeticiones=3)
    assert (sub["ari_vs_modelo_completo"] > 0.9).all()
    perf = vk.perfiles(df, limpio, X, k=4)
    assert perf["cantidad"].sum() == len(limpio)
    assert perf["tasa_deslizamiento_pct"].between(0, 100).all()
    assert perf["nombre"].nunique() == 4
    # Cambiar la etiqueta no cambia los grupos (solo la interpretación)
    otra = df.assign(deslizamiento_ocurrido=1 - df["deslizamiento_ocurrido"])
    assert vk.perfiles(otra, limpio, X, k=4)["cantidad"].tolist() == perf["cantidad"].tolist()
    rel = vk.relacion_objetivo(df, limpio, X, k=4)
    assert rel["p_valor"] < 0.05 and 0 <= rel["v_cramer"] <= 1


def test_rutas_de_salida_separan_evidencia_historica():
    for escenario in ("A", "B"):
        actual = Path("resultados_evaluacion") / "actual" / escenario
        assert ev.carpeta_escenario(escenario) == actual
        assert vk.carpeta({"escenario": escenario}) == actual
    with pytest.raises(ValueError):
        ev.carpeta_escenario("../historico_v1")
    with pytest.raises(ValueError):
        vk.carpeta({"escenario": "../historico_v1"})
