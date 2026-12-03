"""Evaluación académica A/B con preprocesamiento dentro de cada fold. No reproduce el bundle servido."""
import argparse
import hashlib
import json
from itertools import combinations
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
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score, balanced_accuracy_score,
                             average_precision_score, matthews_corrcoef, brier_score_loss)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from preprocesamiento_datos import GeoRiskPreprocessor, verify_scenario_dataset, logical_csv_sha256
from sklearn.tree import DecisionTreeClassifier

SEMILLA = 42
DATASET = "Dataset_10000_Bolivia_Sintetico.csv"
DATASETS = {"A": DATASET, "B": "Dataset_10000_Bolivia_Sintetico_B.csv"}
SALIDA = "resultados_evaluacion"
TARGET = "deslizamiento_ocurrido"
NUMERICAS = ["precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm",
             "pendiente_grados", "elevacion_m", "humedad_pct"]
CATEGORICAS = ["departamento", "tipo_suelo", "geologia"]

# Métricas: F1-macro y recall de "Ocurre" son las del proyecto (sección 2 del notebook CRISP-DM)
METRICAS = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "roc_auc": "roc_auc",
}
METRICA_PRINCIPAL = "f1_macro"
ORDEN_METRICAS = list(METRICAS)

NOMBRES = {
    "referencia": "Referencia (siempre 'No ocurre')",
    "logistica": "Regresión logística",
    "arbol": "Árbol de decisión",
    "rf_anterior": "Random Forest anterior (prof. 10)",
    "rf_develop": "Random Forest actual (Gini, prof. 5)",
}


def construir_modelos():
    """Algoritmos con los hiperparámetros ya definidos en el repositorio (sin modificarlos).

    - referencia: no aprende; sirve de piso para saber si los modelos aportan algo.
    - logistica: Alerta_Deslizamientos_CRISP_DM.ipynb, sección 8 (modelo base).
    - arbol: "Modelo de Arboles de Decision.md" (max_depth=5, min_samples_leaf=15).
    - rf_anterior: train_model.py antes del PR #2 (max_depth=10), modelo histórico del sistema.
    - rf_develop: train_model.py actual de develop, desde el PR #2 (Gini, max_depth=5,
      min_samples_split=10). Configuración del clasificador servido, no sus artefactos ni su partición.
    """
    return {
        "referencia": DummyClassifier(strategy="constant", constant=0, random_state=SEMILLA),
        "logistica": LogisticRegression(random_state=SEMILLA, max_iter=1000),
        "arbol": DecisionTreeClassifier(max_depth=5, min_samples_leaf=15, random_state=SEMILLA),
        "rf_anterior": RandomForestClassifier(n_estimators=100, max_depth=10,
                                              random_state=SEMILLA, class_weight="balanced"),
        "rf_develop": RandomForestClassifier(n_estimators=100, criterion="gini", max_depth=5,
                                           min_samples_split=10, random_state=SEMILLA,
                                           class_weight="balanced"),
    }


def cargar_datos(ruta=DATASET, *, scenario="A"):
    ruta = Path(ruta)
    if ruta.name != DATASETS[scenario]:
        raise ValueError("El nombre del dataset no corresponde al escenario.")
    verify_scenario_dataset(ruta, scenario)
    df = pd.read_csv(ruta)
    expected = {"A": (5618, 4382, 4755), "B": (5772, 4228, 0)}[scenario]
    rain = df[NUMERICAS[:3]]
    incoherent = int(((rain.iloc[:, 0] > rain.iloc[:, 1]) |
                      (rain.iloc[:, 1] > rain.iloc[:, 2])).sum())
    if len(df) != 10000 or df.shape[1] != 13 or df.isna().any().any() or (
        int((df[TARGET] == 0).sum()), int((df[TARGET] == 1).sum()), incoherent
    ) != expected or df["id_registro"].duplicated().any():
        raise ValueError("El escenario no coincide con los datos académicos esperados.")
    if scenario == "B" and logical_csv_sha256(ruta) != "b85a0233be42d9c3ffd5b67a531f6152b5c003973863685e5a06beee076dcc46":
        raise ValueError("Firma portátil del escenario B no reconocida.")
    return preparar(df)


def preparar(df):
    """Selecciona columnas sin aprender transformaciones antes del split."""
    y = df[TARGET].copy()
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError("La etiqueta debe ser binaria exacta.")
    return df[NUMERICAS + CATEGORICAS].copy(), y.astype(int)


def crear_pipeline(estimador):
    """Ajusta preprocesamiento y SMOTE dentro de cada fold; referencia sin remuestreo."""
    return Pipeline([
        ("preprocesamiento", GeoRiskPreprocessor(winsorize=False)),
        ("smote", "passthrough" if isinstance(estimador, DummyClassifier)
         else SMOTE(random_state=SEMILLA, k_neighbors=5)),
        ("modelo", estimador),
    ])


def holm(pvalues):
    """Ajuste Holm de todos los contrastes planificados; NaN permanece no evaluable."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(p), np.nan)
    indices = sorted(np.flatnonzero(np.isfinite(p)), key=lambda i: p[i])
    previous = 0.0
    for rank, index in enumerate(indices):
        previous = max(previous, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = previous
    return adjusted


def prueba_t_corregida(dif, n_train, n_test):
    """Prueba t pareada corregida para validación cruzada repetida (Nadeau y Bengio, 2003).

    Corrige que los pliegues comparten datos; sin la corrección, los p-valores salen
    demasiado optimistas. `dif` = diferencia por pliegue entre dos modelos."""
    dif = np.asarray(dif, dtype=float)
    k = len(dif)
    varianza = dif.var(ddof=1)
    if k < 2 or not np.isfinite(varianza) or varianza == 0:
        return float("nan"), float("nan")
    t = dif.mean() / np.sqrt((1.0 / k + n_test / n_train) * varianza)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def metricas_prueba(y_real, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_real, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_real, y_pred),
        "precision": precision_score(y_real, y_pred, zero_division=0),
        "recall": recall_score(y_real, y_pred, zero_division=0),
        "f1": f1_score(y_real, y_pred, zero_division=0),
        "f1_macro": f1_score(y_real, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_real, y_prob),
        "balanced_accuracy": balanced_accuracy_score(y_real, y_pred),
        "average_precision": average_precision_score(y_real, y_prob),
        "mcc": matthews_corrcoef(y_real, y_pred),
        "brier": brier_score_loss(y_real, y_prob),
        "VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp),
    }


def evaluar(X, y, n_splits=5, n_repeats=3, test_size=0.2):
    """Evalúa todos los modelos bajo las mismas condiciones.

    Devuelve un diccionario con: cv_folds, cv_resumen, test, comparacion y (n_train, n_test).
    """
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=SEMILLA, stratify=y)
    # Un único objeto de validación: con semilla fija genera los MISMOS pliegues para cada modelo
    cv = list(RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEMILLA).split(X_tr, y_tr))

    filas_folds, filas_test = [], []
    for clave, estimador in construir_modelos().items():
        nombre = NOMBRES[clave]
        pipe = crear_pipeline(estimador)

        res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=METRICAS, n_jobs=1, error_score="raise")
        for i in range(n_splits * n_repeats):
            fila = {"modelo": nombre, "pliegue": i + 1}
            fila.update({m: float(res[f"test_{m}"][i]) for m in ORDEN_METRICAS})
            filas_folds.append(fila)

        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        prob = pipe.predict_proba(X_te)[:, 1]
        fila = {"modelo": nombre}
        fila.update(metricas_prueba(y_te, pred, prob))
        filas_test.append(fila)

    cv_folds = pd.DataFrame(filas_folds)
    agrupado = cv_folds.groupby("modelo", sort=False)[ORDEN_METRICAS]
    resumen = agrupado.mean().add_suffix("_media").join(agrupado.std(ddof=1).add_suffix("_desv"))
    resumen = resumen.reset_index()
    test = pd.DataFrame(filas_test)

    medias = cv_folds.groupby("modelo", sort=False)[METRICA_PRINCIPAL].mean()
    mejor = medias.idxmax()
    # Todos los pares se fijan antes de observar las medias; Holm por escenario.
    ratios = np.asarray([len(val) / len(tr) for tr, val in cv])
    ratio = float(ratios.mean())
    filas_cmp = []
    for first, second in combinations(medias.index, 2):
        a = cv_folds[cv_folds["modelo"] == first][METRICA_PRINCIPAL].to_numpy()
        b = cv_folds[cv_folds["modelo"] == second][METRICA_PRINCIPAL].to_numpy()
        diff = a - b
        t, p = prueba_t_corregida(diff, n_train=1, n_test=ratio)
        se = np.sqrt((1 / len(diff) + ratio) * diff.var(ddof=1))
        margin = stats.t.ppf(.975, len(diff)-1) * se
        filas_cmp.append({"modelo_1": first, "modelo_2": second,
                          "diferencia_f1_macro": float(diff.mean()), "t": t,
                          "p_valor": p, "ic95_inferior_no_ajustado": float(diff.mean()-margin),
                          "ic95_superior_no_ajustado": float(diff.mean()+margin),
                          "ratio_validacion_entrenamiento": ratio, "gl": len(diff)-1})
    comparacion = pd.DataFrame(filas_cmp)
    comparacion["p_holm"] = holm(comparacion["p_valor"])
    comparacion["diferencia_significativa_p<0.05"] = comparacion["p_holm"] < .05
    indices = {"train": [int(i) for i in X_tr.index], "test": [int(i) for i in X_te.index],
               "folds": [{"train": [int(i) for i in X_tr.index[tr]],
                          "validation": [int(i) for i in X_tr.index[val]]} for tr, val in cv]}

    return {"cv_folds": cv_folds, "cv_resumen": resumen, "test": test,
            "comparacion": comparacion, "mejor": mejor,
            "n_train": len(X_tr), "n_test": len(X_te), "indices": indices}


def guardar_tablas(res, carpeta=SALIDA):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    res["cv_folds"].round(6).to_csv(carpeta / "cv_por_pliegue.csv", index=False)
    res["cv_resumen"].round(4).to_csv(carpeta / "cv_resumen.csv", index=False)
    res["test"].round(4).to_csv(carpeta / "test_resultados.csv", index=False)
    res["comparacion"].to_csv(carpeta / "comparacion_estadistica.csv", index=False)


def graficar(res, carpeta=SALIDA):
    """Tres gráficos: métricas medias con desviación, dispersión por pliegue y matrices de confusión."""
    import sys
    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:   # en un notebook no se cambia el motor gráfico
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    resumen = res["cv_resumen"].set_index("modelo")
    modelos = list(resumen.index)
    resalta = res["mejor"]
    gris, dorado, oscuro = "#b9b0c8", "#e0a42e", "#232133"

    # 1) Métricas principales con barras de error (media +/- desviación entre pliegues)
    fig, ejes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metrica, titulo in zip(ejes, ["f1_macro", "recall"],
                                   ["F1-macro (desempeño general)", "Recall de 'Ocurre' (detección)"]):
        medias = resumen[f"{metrica}_media"].to_numpy()
        desv = resumen[f"{metrica}_desv"].to_numpy()
        colores = [dorado if m == resalta else gris for m in modelos]
        pos = np.arange(len(modelos))
        ax.barh(pos, medias, xerr=desv, color=colores, ecolor=oscuro, capsize=4)
        ax.set_yticks(pos)
        ax.set_yticklabels(modelos)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(titulo, fontsize=13, fontweight="bold")
        ax.set_xlabel("Media de la validación cruzada (línea = desviación)")
        for p, m, d in zip(pos, medias, desv):
            ax.text(m + d + 0.02, p, f"{m:.3f}", va="center", fontsize=11)
    fig.suptitle("Comparación de algoritmos: validación cruzada 5x3 (mismas condiciones)", fontsize=14)
    fig.text(0.5, 0.005, "Dorado = mayor F1-macro medio en validación cruzada; consultar contrastes ajustados.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(carpeta / "grafico_1_metricas_principales.png", dpi=150)
    plt.close(fig)

    # 2) Dispersión de F1-macro por pliegue (qué tan estable es cada modelo)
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
    ax.set_title("Dispersión de F1-macro por pliegue (sin referencia)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(carpeta / "grafico_2_dispersion_pliegues.png", dpi=150)
    plt.close(fig)

    # 3) Matrices de confusión sobre el 20 % de prueba
    test = res["test"].set_index("modelo")
    fig, ejes = plt.subplots(1, len(modelos), figsize=(3.6 * len(modelos), 3.9))
    vmax = int(test[["VN", "FP", "FN", "VP"]].to_numpy().max())
    for ax, m in zip(np.atleast_1d(ejes), modelos):
        f = test.loc[m]
        matriz = np.array([[f["VN"], f["FP"]], [f["FN"], f["VP"]]])
        ax.imshow(matriz, cmap="Purples", vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(matriz[i, j]), ha="center", va="center", fontsize=14,
                        color="white" if matriz[i, j] > vmax / 2 else oscuro)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No ocurre", "Ocurre"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["No ocurre", "Ocurre"], fontsize=9)
        ax.set_xlabel("Predicho")
        ax.set_title(m.replace(" (", "\n("), fontsize=10)
    np.atleast_1d(ejes)[0].set_ylabel("Real")
    fig.suptitle("Matrices de confusión en los 2.000 registros de prueba", fontsize=13)
    fig.tight_layout()
    fig.savefig(carpeta / "grafico_3_matrices_confusion.png", dpi=150)
    plt.close(fig)


def verificar_reproducibilidad(X, y, **kwargs):
    """Ejecuta la evaluación dos veces y comprueba que los resultados son idénticos."""
    a = evaluar(X, y, **kwargs)
    b = evaluar(X, y, **kwargs)
    iguales = (a["cv_folds"].equals(b["cv_folds"]) and a["test"].equals(b["test"])
               and a["comparacion"].equals(b["comparacion"]))
    return iguales



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["A", "B"], required=True)
    parser.add_argument("--verificar", action="store_true")
    args = parser.parse_args()
    path = Path(DATASETS[args.scenario])
    X, y = cargar_datos(path, scenario=args.scenario)
    res = evaluar(X, y)
    out = Path(SALIDA) / "actual" / args.scenario
    guardar_tablas(res, out)
    graficar(res, out)
    metadata = {
        "scenario": args.scenario, "dataset": path.name,
        "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dataset_logical_sha256": logical_csv_sha256(path),
        "seed": SEMILLA, "protocol": "stratified 80/20, repeated stratified CV 5x3, fold-local preprocessing",
        "split_index_kind": "zero-based row positions in verified CSV",
        "indices": res["indices"], "selection": res["mejor"],
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "scipy")},
    }
    (out / "protocolo.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(res["test"].to_string(index=False))
    if args.verificar and not verificar_reproducibilidad(X, y):
        raise SystemExit("La evaluación no se reprodujo.")


if __name__ == "__main__":
    main()
