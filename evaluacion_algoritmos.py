"""Evaluación comparativa y reproducible de los clasificadores de GeoRisk AI (escenarios A y B).

Responsable: Integrante 4 (rama feat/comparacion-algoritmos).

Qué hace:
  1. Carga el escenario A (dataset original) o B (lluvias coherentes) con los generadores del
     repositorio, verifica su manifiesto/hash y sus conteos esperados, y aplica la validación
     determinista del contrato de preprocesamiento (`validate_and_clean_dataset`).
  2. Separa 80 % entrenamiento / 20 % prueba (estratificado, semilla 42).
  3. Compara cinco clasificadores bajo EXACTAMENTE las mismas condiciones dentro de cada escenario:
     mismos índices de entrenamiento y validación, mismo pipeline y misma semilla.
     Todo lo que se aprende de los datos (medianas, modas, codificación, escalado y SMOTE) se
     ajusta SOLO con la parte de entrenamiento de cada pliegue, mediante `GeoRiskPreprocessor`
     dentro de un Pipeline. No hay transformaciones ajustadas antes de la separación.
  4. Validación cruzada estratificada repetida (5 pliegues x 3 repeticiones) y una única medición
     en el 20 % de prueba. La selección del mejor modelo usa SOLO la validación cruzada.
  5. Comparación estadística: prueba t corregida de Nadeau y Bengio, intervalo de confianza del
     95 % y ajuste de Holm por comparaciones múltiples.
  6. Análisis de sensibilidad del protocolo: la misma comparación sin SMOTE.

Importante:
  - EVALÚA las configuraciones existentes; no ajusta hiperparámetros (tarea del Integrante 1).
  - "Random Forest – configuración actual" usa los hiperparámetros de train_model.py, pero NO es
    el artefacto servido por la API: train_model.py usa otra partición (StratifiedGroupKFold).
  - A y B son dos simulaciones distintas: sus resultados no están pareados y sus diferencias no
    prueban causalidad.

Uso (desde la carpeta del proyecto):
    python evaluacion_algoritmos.py               # A y B -> resultados_evaluacion/actual/A|B/
    python evaluacion_algoritmos.py --verificar   # además comprueba la reproducibilidad
    python evaluacion_algoritmos.py --scenario A  # solo A -> resultados_evaluacion/actual/A/
                                                  # (formato del flujo evaluacion-ab.yml)
"""
import argparse
import hashlib
import json
import platform
import runpy
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, make_scorer,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier

from preprocesamiento_datos import (FEATURES, TARGET, GeoRiskPreprocessor, _rainfall_inconsistency,
                                    logical_csv_sha256, sha256_file, validate_and_clean_dataset,
                                    verify_scenario_dataset)

SEMILLA = 42
SALIDA = Path("resultados_evaluacion") / "actual"
PROHIBIDAS = ["id_registro", "score_riesgo_bruto", "indice_riesgo_deslizamiento", TARGET]

ESCENARIOS = {
    "A": {"archivo": "Dataset_10000_Bolivia_Sintetico.csv",
          "generador": "Dataset_10000_Bolivia_Sintetico.py",
          "version": "original-scenario-a",
          "esperado": {"registros": 10000, "negativos": 5618, "positivos": 4382, "incoherentes": 4755}},
    "B": {"archivo": "Dataset_10000_Bolivia_Sintetico_B.csv",
          "generador": "Dataset_10000_Bolivia_Sintetico_B.py",
          "version": "scenario-b-coherent-rain-v1",
          "esperado": {"registros": 10000, "negativos": 5772, "positivos": 4228, "incoherentes": 0,
                       "sha256_logico": "b85a0233be42d9c3ffd5b67a531f6152b5c003973863685e5a06beee076dcc46"}},
}


# F1-macro (principal) y recall de "Ocurre" son las métricas del proyecto.
METRICAS = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "mcc": make_scorer(matthews_corrcoef),
    "brier": "neg_brier_score",            # sklearn lo da negativo; se invierte al guardar
}
METRICA_PRINCIPAL = "f1_macro"
ORDEN_METRICAS = list(METRICAS)

NOMBRES = {
    "referencia": "Referencia (siempre 'No ocurre')",
    "logistica": "Regresión logística",
    "arbol": "Árbol de decisión",
    "rf_historico": "Random Forest histórico (prof. 10)",
    "rf_actual": "Random Forest config. actual (Gini, prof. 5)",
}


def construir_modelos():
    """Configuraciones ya documentadas en el repositorio (sin modificarlas).

    - referencia: no aprende; piso de comparación.
    - logistica: Alerta_Deslizamientos_CRISP_DM.ipynb, sección 8 (modelo base).
    - arbol: "Modelo de Arboles de Decision.md" (max_depth=5, min_samples_leaf=15).
    - rf_historico: train_model.py antes del PR #2 (max_depth=10).
    - rf_actual: hiperparámetros de train_model.py actual (PR #2). Es la CONFIGURACIÓN del modelo
      servido evaluada con este protocolo, no el artefacto que carga la API.
    """
    return {
        "referencia": DummyClassifier(strategy="constant", constant=0, random_state=SEMILLA),
        "logistica": LogisticRegression(random_state=SEMILLA, max_iter=1000),
        "arbol": DecisionTreeClassifier(max_depth=5, min_samples_leaf=15, random_state=SEMILLA),
        "rf_historico": RandomForestClassifier(n_estimators=100, max_depth=10,
                                               random_state=SEMILLA, class_weight="balanced"),
        "rf_actual": RandomForestClassifier(n_estimators=100, criterion="gini", max_depth=5,
                                            min_samples_split=10, random_state=SEMILLA,
                                            class_weight="balanced"),
    }


# ---------------------------------------------------------------- datos
def _generar(escenario):
    runpy.run_path(ESCENARIOS[escenario]["generador"], run_name="__main__")


def predictores(df):
    """Solo las 9 variables del contrato. Nunca id, score, índice ni la variable objetivo."""
    X = df[FEATURES].copy()
    assert not set(PROHIBIDAS) & set(X.columns)
    return X


def preparar(crudo, escenario="A"):
    """Validación determinista del contrato (no aprende nada de los datos) y separación X, y."""
    limpio, _ = validate_and_clean_dataset(crudo, scenario=escenario,
                                           generator_version=ESCENARIOS[escenario]["version"])
    return predictores(limpio), limpio[TARGET].astype(int)


def cargar_escenario(escenario):
    """Devuelve X, y y la ficha del dataset (hashes, conteos). Falla si no coincide lo esperado."""
    cfg = ESCENARIOS[escenario]
    ruta = Path(cfg["archivo"])
    if not ruta.exists():
        _generar(escenario)
    manifiesto = verify_scenario_dataset(ruta, escenario)
    crudo = pd.read_csv(ruta)
    X, y = preparar(crudo, escenario)
    ficha = {
        "escenario": escenario,
        "archivo": cfg["archivo"],
        "generador": cfg["generador"],
        "version_generador": cfg["version"],
        "sha256_fisico": sha256_file(ruta),
        "sha256_logico": logical_csv_sha256(ruta),
        "manifiesto_verificado": manifiesto is not None,
        "registros": int(len(crudo)),
        "negativos": int((crudo[TARGET] == 0).sum()),
        "positivos": int((crudo[TARGET] == 1).sum()),
        "incoherentes": int(_rainfall_inconsistency(crudo)["filas_incoherentes"]),
        "registros_tras_validacion": int(len(X)),
    }
    for clave, valor in cfg["esperado"].items():
        if ficha[clave] != valor:
            raise ValueError(f"Escenario {escenario}: {clave}={ficha[clave]}, se esperaba {valor}")
    return X, y, ficha


# ---------------------------------------------------------------- modelos y estadística
def crear_pipeline(estimador, smote=True):
    """Todo lo aprendido de los datos se ajusta solo con el entrenamiento de cada pliegue.

    La referencia constante no se remuestrea: SMOTE no cambia lo que predice."""
    pasos = [("preprocesamiento", GeoRiskPreprocessor(winsorize=False))]
    if smote and not isinstance(estimador, DummyClassifier):
        pasos.append(("smote", SMOTE(random_state=SEMILLA, k_neighbors=5)))
    pasos.append(("modelo", estimador))
    return Pipeline(pasos)


def prueba_t_corregida(dif, n_train, n_test, nivel=0.95):
    """Prueba t pareada corregida para validación cruzada repetida (Nadeau y Bengio, 2003).

    `dif`: diferencia por pliegue entre dos modelos (k*r valores).
    `n_train`, `n_test`: tamaños de entrenamiento y VALIDACIÓN de cada pliegue.
    Varianza corregida: (1/J + n_test/n_train) * s^2, con J = k*r y J - 1 grados de libertad.
    Devuelve t, p bilateral, error estándar e intervalo de confianza de la diferencia media.
    """
    dif = np.asarray(dif, dtype=float)
    j = len(dif)
    varianza = dif.var(ddof=1)
    if varianza == 0:
        nan = float("nan")
        return {"t": nan, "p": nan, "ee": nan, "ic_inf": nan, "ic_sup": nan, "gl": j - 1}
    razon_media = np.mean(np.asarray(n_test, dtype=float) / np.asarray(n_train, dtype=float))
    ee = np.sqrt((1.0 / j + razon_media) * varianza)
    t = dif.mean() / ee
    p = 2 * stats.t.sf(abs(t), df=j - 1)
    margen = stats.t.ppf(0.5 + nivel / 2, df=j - 1) * ee
    return {"t": float(t), "p": float(p), "ee": float(ee), "gl": j - 1,
            "ic_inf": float(dif.mean() - margen), "ic_sup": float(dif.mean() + margen)}


def holm(p_valores):
    """Ajuste de Holm-Bonferroni (controla el error de familia de las comparaciones)."""
    p = np.asarray(p_valores, dtype=float)
    orden = np.argsort(p)
    m = len(p)
    ajustado = np.full(m, np.nan)
    acumulado = 0.0
    for rango, i in enumerate(orden):
        # Un par no calculable conserva su lugar en la familia planificada.
        if not np.isfinite(p[i]):
            continue
        acumulado = max(acumulado, min(1.0, (m - rango) * p[i]))
        ajustado[i] = acumulado
    return ajustado


def texto_p(p):
    """No escribe p = 0: los valores muy pequeños se informan como '< 0,001'."""
    if np.isnan(p):
        return "no calculable"
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def metricas_prueba(y_real, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_real, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_real, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_real, y_pred),
        "precision": precision_score(y_real, y_pred, zero_division=0),
        "recall": recall_score(y_real, y_pred, zero_division=0),
        "f1": f1_score(y_real, y_pred, zero_division=0),
        "f1_macro": f1_score(y_real, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_real, y_prob),
        "average_precision": average_precision_score(y_real, y_prob),
        "mcc": matthews_corrcoef(y_real, y_pred),
        "brier": brier_score_loss(y_real, y_prob),
        "VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp),
    }


def _sha_indices(indices):
    return hashlib.sha256(json.dumps([int(i) for i in indices]).encode()).hexdigest()


def evaluar(X, y, n_splits=5, n_repeats=3, test_size=0.2, smote=True):
    """Evalúa todos los modelos con los mismos índices. Devuelve tablas y la partición usada."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=SEMILLA, stratify=y)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEMILLA)
    pliegues = list(cv.split(X_tr, y_tr))          # MISMOS índices para todos los modelos
    n_train_pliegue = [len(t) for t, _ in pliegues]
    n_val_pliegue = [len(v) for _, v in pliegues]

    filas_folds, filas_test = [], []
    for clave, estimador in construir_modelos().items():
        nombre = NOMBRES[clave]
        pipe = crear_pipeline(estimador, smote=smote)
        res = cross_validate(pipe, X_tr, y_tr, cv=pliegues, scoring=METRICAS, n_jobs=1)
        for i in range(len(pliegues)):
            fila = {"modelo": nombre, "pliegue": i + 1}
            for m in ORDEN_METRICAS:
                valor = float(res[f"test_{m}"][i])
                fila[m] = -valor if m == "brier" else valor
            filas_folds.append(fila)
        pipe.fit(X_tr, y_tr)
        fila = {"modelo": nombre}
        fila.update(metricas_prueba(y_te, pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]))
        filas_test.append(fila)

    cv_folds = pd.DataFrame(filas_folds)
    agrupado = cv_folds.groupby("modelo", sort=False)[ORDEN_METRICAS]
    resumen = agrupado.mean().add_suffix("_media").join(agrupado.std(ddof=1).add_suffix("_desv"))
    resumen = resumen.reset_index()

    # Mejor modelo elegido SOLO con la validación cruzada (nunca con la prueba)
    medias = cv_folds.groupby("modelo", sort=False)[METRICA_PRINCIPAL].mean()
    mejor = medias.idxmax()
    # Análisis exploratorio: la familia de cuatro se elige después de ver la CV.
    base = cv_folds.loc[cv_folds["modelo"] == mejor, METRICA_PRINCIPAL].to_numpy()
    filas_cmp = []
    for nombre in medias.index:
        if nombre == mejor:
            continue
        otro = cv_folds.loc[cv_folds["modelo"] == nombre, METRICA_PRINCIPAL].to_numpy()
        dif = base - otro
        r = prueba_t_corregida(dif, n_train=n_train_pliegue, n_test=n_val_pliegue)
        filas_cmp.append({"mejor_modelo": mejor, "comparado_con": nombre,
                          "diferencia_f1_macro": float(dif.mean()),
                          "ic95_inf": r["ic_inf"], "ic95_sup": r["ic_sup"],
                          "diferencia_estandarizada": float(dif.mean() / dif.std(ddof=1))
                          if dif.std(ddof=1) > 0 else float("nan"),
                          "t": r["t"], "gl": r["gl"], "p_valor": r["p"]})
    comparacion = pd.DataFrame(filas_cmp)
    comparacion["p_holm"] = holm(comparacion["p_valor"])
    todos_los_pares = comparar_todos_los_pares(cv_folds, list(medias.index),
                                               n_train_pliegue, n_val_pliegue)
    comparacion["p_holm_texto"] = comparacion["p_holm"].map(texto_p)
    comparacion["diferencia_significativa_holm_0.05"] = comparacion["p_holm"] < 0.05

    particion = {
        "separacion": "train_test_split estratificado 80/20, random_state=42",
        "validacion": f"RepeatedStratifiedKFold({n_splits}x{n_repeats}), random_state=42",
        "n_entrenamiento": int(len(X_tr)), "n_prueba": int(len(X_te)),
        "n_entrenamiento_por_pliegue": n_train_pliegue,
        "n_validacion_por_pliegue": n_val_pliegue,
        "sha256_indices_prueba": _sha_indices(X_te.index),
        "sha256_indices_pliegues": _sha_indices(np.concatenate([v for _, v in pliegues])),
    }
    return {"cv_folds": cv_folds, "cv_resumen": resumen, "test": pd.DataFrame(filas_test),
            "comparacion": comparacion, "todos_los_pares": todos_los_pares, "mejor": mejor,
            "particion": particion, "smote": smote}


def comparar_todos_los_pares(cv_folds, modelos, n_train, n_test):
    """Análisis principal: diez pares planificados de antemano, con Holm sobre la familia."""
    por_pliegue = cv_folds.pivot(index="pliegue", columns="modelo", values=METRICA_PRINCIPAL)
    filas = []
    for i, a in enumerate(modelos):
        for b in modelos[i + 1:]:
            diferencia = (por_pliegue[a] - por_pliegue[b]).to_numpy()
            r = prueba_t_corregida(diferencia, n_train=n_train, n_test=n_test)
            filas.append({"modelo_a": a, "modelo_b": b, "diferencia_f1_macro_a_menos_b": float(diferencia.mean()),
                          "ic95_inf": r["ic_inf"], "ic95_sup": r["ic_sup"], "t": r["t"], "gl": r["gl"],
                          "p_valor": r["p"]})
    tabla = pd.DataFrame(filas)
    tabla["p_holm"] = holm(tabla["p_valor"])
    tabla["p_holm_texto"] = tabla["p_holm"].map(texto_p)
    tabla["diferencia_significativa_holm_0.05"] = tabla["p_holm"] < 0.05
    return tabla


def sensibilidad_smote(res_con, res_sin):
    """Compara el protocolo común (con SMOTE) contra el mismo protocolo sin SMOTE."""
    a = res_con["cv_resumen"].set_index("modelo")
    b = res_sin["cv_resumen"].set_index("modelo")
    tabla = pd.DataFrame({
        "f1_macro_con_smote": a["f1_macro_media"], "f1_macro_sin_smote": b["f1_macro_media"],
        "recall_con_smote": a["recall_media"], "recall_sin_smote": b["recall_media"],
        "roc_auc_con_smote": a["roc_auc_media"], "roc_auc_sin_smote": b["roc_auc_media"],
    })
    tabla["mejor_por_f1_macro_con_smote"] = tabla.index == res_con["mejor"]
    tabla["mejor_por_f1_macro_sin_smote"] = tabla.index == res_sin["mejor"]
    return tabla.reset_index()


def versiones():
    paquetes = ["scikit-learn", "imbalanced-learn", "pandas", "numpy", "scipy", "matplotlib"]
    return {"python": platform.python_version(), **{p: version(p) for p in paquetes}}


# ---------------------------------------------------------------- salidas
def carpeta_escenario(escenario):
    """Los resultados nuevos nunca se escriben en las carpetas históricas."""
    if escenario not in ESCENARIOS:
        raise ValueError("El escenario debe ser A o B")
    return SALIDA / escenario


def guardar_tablas(res, ficha, sensibilidad=None):
    carpeta = carpeta_escenario(ficha["escenario"])
    carpeta.mkdir(parents=True, exist_ok=True)
    res["cv_folds"].round(6).to_csv(carpeta / "cv_por_pliegue.csv", index=False)
    res["cv_resumen"].round(4).to_csv(carpeta / "cv_resumen.csv", index=False)
    res["test"].round(4).to_csv(carpeta / "test_resultados.csv", index=False)
    cmp_ = res["comparacion"].copy()
    redondear = [c for c in cmp_.columns if cmp_[c].dtype.kind == "f" and not c.startswith("p_")]
    cmp_[redondear] = cmp_[redondear].round(4)
    cmp_.to_csv(carpeta / "comparacion_estadistica.csv", index=False, float_format="%.6g")
    pares = res["todos_los_pares"].copy()
    redondear = [c for c in pares.columns if pares[c].dtype.kind == "f" and not c.startswith("p_")]
    pares[redondear] = pares[redondear].round(4)
    pares.to_csv(carpeta / "comparacion_todos_los_pares.csv", index=False, float_format="%.6g")
    if sensibilidad is not None:
        sensibilidad.round(4).to_csv(carpeta / "sensibilidad_smote.csv", index=False)
    manifiesto = {"dataset": ficha, "particion": res["particion"],
                  "protocolo_principal": "GeoRiskPreprocessor + SMOTE + modelo, ajustados por pliegue",
                  "inferencia_principal": "comparacion_todos_los_pares.csv (10 pares planificados)",
                  "comparacion_exploratoria": "comparacion_estadistica.csv (mejor media vs. otros 4)",
                  "metrica_principal": METRICA_PRINCIPAL, "semilla": SEMILLA,
                  "modelos": NOMBRES, "versiones": versiones()}
    texto = json.dumps(manifiesto, ensure_ascii=False, indent=2)
    (carpeta / "manifiesto_evaluacion.json").write_text(texto, encoding="utf-8")
    # Alias para consumidores del contrato inicial del flujo A/B.
    (carpeta / "protocolo.json").write_text(texto, encoding="utf-8")


def graficar(res, escenario):
    """Tres gráficos: métricas medias, dispersión por pliegue y matrices de confusión."""
    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:   # en un notebook no se cambia el motor gráfico
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    carpeta = carpeta_escenario(escenario)
    carpeta.mkdir(parents=True, exist_ok=True)
    resumen = res["cv_resumen"].set_index("modelo")
    modelos = list(resumen.index)
    resalta = res["mejor"]
    gris, dorado, oscuro = "#b9b0c8", "#e0a42e", "#232133"

    fig, ejes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metrica, titulo in zip(ejes, ["f1_macro", "recall"],
                                   ["F1-macro (desempeño general)", "Recall de 'Ocurre' (detección)"]):
        medias = resumen[f"{metrica}_media"].to_numpy()
        desv = resumen[f"{metrica}_desv"].to_numpy()
        pos = np.arange(len(modelos))
        ax.barh(pos, medias, xerr=desv, color=[dorado if m == resalta else gris for m in modelos],
                ecolor=oscuro, capsize=4)
        ax.set_yticks(pos)
        ax.set_yticklabels(modelos)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(titulo, fontsize=13, fontweight="bold")
        ax.set_xlabel("Media de la validación cruzada (línea = desviación)")
        for p_, m_, d_ in zip(pos, medias, desv):
            ax.text(m_ + d_ + 0.02, p_, f"{m_:.3f}", va="center", fontsize=11)
    fig.suptitle(f"Escenario {escenario}: comparación de algoritmos, validación cruzada 5x3", fontsize=14)
    fig.text(0.5, 0.005, "Dorado = mejor F1-macro en validación cruzada. Ver comparacion_todos_los_pares.csv "
             "(p ajustados por Holm).", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(carpeta / "grafico_1_metricas_principales.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    reales = [m for m in modelos if not m.startswith("Referencia")]
    datos = [res["cv_folds"].loc[res["cv_folds"]["modelo"] == m, METRICA_PRINCIPAL] for m in reales]
    caja = ax.boxplot(datos, patch_artist=True, widths=0.55)
    for parte, m in zip(caja["boxes"], reales):
        parte.set_facecolor(dorado if m == resalta else gris)
    for mediana in caja["medians"]:
        mediana.set_color(oscuro)
    ax.set_xticks(range(1, len(reales) + 1))
    ax.set_xticklabels([m.replace(" (", "\n(").replace(", ", ",\n") for m in reales], fontsize=9)
    ax.set_ylabel("F1-macro por pliegue")
    ax.set_title(f"Escenario {escenario}: estabilidad de cada modelo en los 15 pliegues "
                 "(sin la referencia)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(carpeta / "grafico_2_dispersion_pliegues.png", dpi=150)
    plt.close(fig)

    test = res["test"].set_index("modelo")
    maximo = int(test[["VN", "FP", "FN", "VP"]].to_numpy().max())
    fig, ejes = plt.subplots(1, len(modelos), figsize=(3.6 * len(modelos), 3.9))
    for ax, m in zip(np.atleast_1d(ejes), modelos):
        f = test.loc[m]
        matriz = np.array([[f["VN"], f["FP"]], [f["FN"], f["VP"]]])
        ax.imshow(matriz, cmap="Purples", vmin=0, vmax=maximo)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(matriz[i, j]), ha="center", va="center", fontsize=14,
                        color="white" if matriz[i, j] > maximo / 2 else oscuro)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No ocurre", "Ocurre"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["No ocurre", "Ocurre"], fontsize=9)
        ax.set_xlabel("Predicho")
        ax.set_title(m.replace(" (", "\n("), fontsize=10)
    np.atleast_1d(ejes)[0].set_ylabel("Real")
    fig.suptitle(f"Escenario {escenario}: matrices de confusión en los {int(test.iloc[0][['VN','FP','FN','VP']].sum())} "
                 "registros de prueba", fontsize=13)
    fig.tight_layout()
    fig.savefig(carpeta / "grafico_3_matrices_confusion.png", dpi=150)
    plt.close(fig)


def resumen_a_vs_b(resultados):
    """Tabla descriptiva A vs B. NO es una comparación pareada ni causal."""
    filas = []
    for esc, res in resultados.items():
        cv = res["cv_resumen"].set_index("modelo")
        te = res["test"].set_index("modelo")
        for m in cv.index:
            filas.append({"escenario": esc, "modelo": m,
                          "f1_macro_cv": cv.loc[m, "f1_macro_media"],
                          "recall_cv": cv.loc[m, "recall_media"],
                          "roc_auc_cv": cv.loc[m, "roc_auc_media"],
                          "f1_macro_prueba": te.loc[m, "f1_macro"],
                          "falsos_negativos_prueba": int(te.loc[m, "FN"]),
                          "positivos_prueba": int(te.loc[m, "FN"] + te.loc[m, "VP"])})
    return pd.DataFrame(filas).round(4)


def verificar_reproducibilidad(X, y, **kwargs):
    """Ejecuta la evaluación dos veces y comprueba que los resultados son idénticos."""
    a = evaluar(X, y, **kwargs)
    b = evaluar(X, y, **kwargs)
    return (a["cv_folds"].equals(b["cv_folds"]) and a["test"].equals(b["test"])
            and a["comparacion"].equals(b["comparacion"])
            and a["todos_los_pares"].equals(b["todos_los_pares"]))


def ejecutar_escenario(escenario):
    X, y, ficha = cargar_escenario(escenario)
    con = evaluar(X, y, smote=True)
    sin = evaluar(X, y, smote=False)
    guardar_tablas(con, ficha, sensibilidad_smote(con, sin))
    graficar(con, escenario)
    return X, y, ficha, con, sin


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # Rutas fijas dentro del proyecto: no se aceptan carpetas externas por línea de comandos
    parser.add_argument("--verificar", action="store_true",
                        help="repite la evaluación y comprueba que da lo mismo")
    parser.add_argument("--scenario", choices=sorted(ESCENARIOS),
                        help="evalúa un solo escenario y guarda en resultados_evaluacion/actual/<A|B>")
    args = parser.parse_args()
    escenarios = [args.scenario] if args.scenario else list(ESCENARIOS)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)

    resultados, ok = {}, True
    for esc in escenarios:
        X, y, ficha, con, _ = ejecutar_escenario(esc)
        resultados[esc] = con
        print(f"\n=== Escenario {esc}: {ficha['registros']} registros, {ficha['positivos']} positivos, "
              f"{ficha['incoherentes']} incoherentes, sha256 {ficha['sha256_logico'][:16]}…")
        cols = ["modelo", "f1_macro_media", "recall_media", "roc_auc_media", "mcc_media", "brier_media"]
        print(con["cv_resumen"][cols].round(4).to_string(index=False))
        print("Mejor por F1-macro (validación cruzada):", con["mejor"])
        print(con["todos_los_pares"][["modelo_a", "modelo_b", "diferencia_f1_macro_a_menos_b", "ic95_inf", "ic95_sup",
                                  "p_valor", "p_holm_texto"]].round(4).to_string(index=False))
        if args.verificar:
            igual = verificar_reproducibilidad(X, y)
            ok = ok and igual
            print("Reproducibilidad:", "OK" if igual else "FALLÓ")
    if not args.scenario:
        Path(SALIDA).mkdir(exist_ok=True)
        resumen_a_vs_b(resultados).to_csv(Path(SALIDA) / "resumen_escenarios_A_B.csv", index=False)
    if args.verificar:
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
