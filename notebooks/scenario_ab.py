"""Reproducible descriptive and model comparison for scenarios A and B."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from platform import python_version
from pathlib import Path
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate, train_test_split


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ids_sha256(values: pd.Series) -> str:
    payload = ",".join(str(int(value)) for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _logical_sha256(frame: pd.DataFrame) -> str:
    """Hash values in a stable JSON representation, independent of CSV newlines."""
    payload = frame.to_json(
        orient="split", index=False, double_precision=15, force_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def physical_coherence_mask(frame: pd.DataFrame) -> pd.Series:
    """Rows satisfying rainfall nesting and physical terrain/moisture bounds."""
    p24 = frame["precipitacion_24h_mm"]
    p3d = frame["precipitacion_3d_mm"]
    p7d = frame["precipitacion_7d_mm"]
    slope = frame["pendiente_grados"]
    humidity = frame["humedad_pct"]
    return (
        p24.ge(0) & p3d.ge(0) & p7d.ge(0)
        & p24.le(p3d) & p3d.le(p7d)
        & slope.between(0, 90, inclusive="both")
        & humidity.between(0, 100, inclusive="both")
    ).fillna(False)


def sensitivity_for_model(
    model,
    frame_train: pd.DataFrame,
    frame_test: pd.DataFrame,
    variables: list[str],
) -> pd.DataFrame:
    """Perturb one variable and score only physically valid positive increases.

    Every holdout row is accounted for. Originally incoherent rows and proposed
    rows that fail the post-perturbation domain check are reported as rejected.
    """
    evaluated_mask = physical_coherence_mask(frame_test)
    coherent_test = frame_test.loc[evaluated_mask]
    baseline = pd.Series(
        model.predict_proba(coherent_test)[:, 1], index=coherent_test.index
    )
    rows = []
    for variable in variables:
        proposal = frame_test[variable] + frame_train[variable].std(ddof=0)
        upper = {
            "precipitacion_24h_mm": frame_test["precipitacion_3d_mm"],
            "precipitacion_3d_mm": frame_test["precipitacion_7d_mm"],
            "precipitacion_7d_mm": np.inf,
            "pendiente_grados": 90.0,
            "humedad_pct": 100.0,
        }[variable]
        bounded = np.minimum(np.maximum(proposal, 0.0), upper)
        clipped = ~np.isclose(bounded, proposal, rtol=0, atol=1e-12)
        candidate = frame_test.copy()
        candidate[variable] = bounded
        delta = candidate[variable] - frame_test[variable]
        candidate_coherent = physical_coherence_mask(candidate)
        effective = delta.gt(0)
        valid = evaluated_mask & candidate_coherent & effective
        unchanged = evaluated_mask & candidate_coherent & delta.eq(0)
        rejected = ~(valid | unchanged)
        valid_indices = valid[valid].index
        if len(valid_indices):
            valid_candidate = candidate.loc[valid_indices]
            changes = (
                model.predict_proba(valid_candidate)[:, 1]
                - baseline.loc[valid_indices].to_numpy()
            )
            mean_change = float(changes.mean())
            mean_abs_change = float(np.abs(changes).mean())
        else:
            mean_change = np.nan
            mean_abs_change = np.nan
        rows.append({
            "variable": variable,
            "observaciones_evaluadas": int(len(frame_test)),
            "observaciones_originalmente_incoherentes": int((~evaluated_mask).sum()),
            "perturbaciones_propuestas": int(len(frame_test)),
            "perturbaciones_recortadas": int(clipped.sum()),
            "perturbaciones_validas": int(valid.sum()),
            "perturbaciones_sin_cambio": int(unchanged.sum()),
            "perturbaciones_rechazadas": int(rejected.sum()),
            "cambio_medio_probabilidad_validas": mean_change,
            "cambio_abs_medio_probabilidad_validas": mean_abs_change,
        })
    return pd.DataFrame(rows)


def _domain_summary(frame: pd.DataFrame, scenario: str, target: str) -> dict:
    p24, p3d, p7d = (
        frame["precipitacion_24h_mm"],
        frame["precipitacion_3d_mm"],
        frame["precipitacion_7d_mm"],
    )
    labels = frame[target].value_counts().reindex([0, 1], fill_value=0)
    return {
        "escenario": scenario,
        "registros": len(frame),
        "columnas": frame.shape[1],
        "nulos": int(frame.isna().sum().sum()),
        "duplicados": int(frame.duplicated().sum()),
        "clase_0": int(labels.loc[0]),
        "clase_1": int(labels.loc[1]),
        "filas_incoherentes_lluvia": int(((p24 > p3d) | (p3d > p7d)).sum()),
        "filas_físicamente_incoherentes": int((~physical_coherence_mask(frame)).sum()),
    }


def _test_metrics(model, X, y, label: str) -> dict:
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "escenario": label,
        "Accuracy": accuracy_score(y, pred),
        "Balanced Accuracy": balanced_accuracy_score(y, pred),
        "Precision positiva": precision_score(y, pred, zero_division=0),
        "Recall positivo": recall_score(y, pred, zero_division=0),
        "F1 binario": f1_score(y, pred, zero_division=0),
        "F1 macro": f1_score(y, pred, average="macro", zero_division=0),
        "ROC-AUC": roc_auc_score(y, prob),
        "Average Precision": average_precision_score(y, prob),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def run_scenario_comparison(
    *,
    root: Path,
    df_a: pd.DataFrame,
    X_train_a: pd.DataFrame,
    X_test_a: pd.DataFrame,
    y_train_a: pd.Series,
    y_test_a: pd.Series,
    modelos_a: dict,
    resultados_cv_a: dict,
    scoring: dict,
    cv,
    vars_num: list[str],
    vars_cat: list[str],
    excluded: list[str],
    target: str,
    random_state: int,
) -> dict:
    """Generate B from the pinned snapshot, compare EDA and evaluate both models."""
    from IPython.display import display

    root = Path(root)
    support = root / "notebooks" / "_support"
    generator_path = support / "Dataset_10000_Bolivia_Sintetico_B.py"
    manifest_path = support / "MANIFIESTO_ESCENARIO_B.json"
    spec = importlib.util.spec_from_file_location("scenario_b_snapshot", generator_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"No se pudo cargar el generador B: {generator_path}")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    generator_sha = _sha256(generator_path)
    df_b = generator.generate_dataset(seed=random_state)

    b_csv = root / "Dataset_10000_Bolivia_Sintetico_B.csv"
    csv_buffer = io.StringIO(newline="")
    df_b.to_csv(csv_buffer, index=False, lineterminator="\n")
    b_csv.write_bytes(csv_buffer.getvalue().encode("utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["generator_file"] == generator_path.name
    hash_a = _sha256(root / "Dataset_10000_Bolivia_Sintetico.csv")
    hash_b = _sha256(b_csv)
    assert generator_sha == manifest["generator_sha256"], "El snapshot B no coincide con el manifiesto."
    assert list(df_b.columns) == manifest["columns"], "El esquema de B no coincide con el manifiesto."
    assert len(df_b) == manifest["records"]
    labels = df_b[target].value_counts().sort_index().astype(int).to_dict()
    assert labels == {int(k): v for k, v in manifest["label_distribution"].items()}
    assert int((~physical_coherence_mask(df_b)).sum()) == manifest["rainfall_incoherent_rows"]

    summary = pd.DataFrame(
        [
            _domain_summary(df_a, "A", target),
            _domain_summary(df_b, "B", target),
        ]
    )
    display(summary)
    print(
        "Generador B commit:", manifest["generator_git_commit"],
        "| SHA-256 generador:", generator_sha,
        "| SHA-256 A:", hash_a,
        "| SHA-256 B (CSV LF):", hash_b,
        "| SHA-256 B (manifiesto original):", manifest["dataset_sha256"],
        "| SHA-256 B (lógico):", _logical_sha256(df_b),
    )

    rain = ["precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm"]
    distribution_rows = []
    for scenario, frame in [("A", df_a), ("B", df_b)]:
        for variable in vars_num:
            distribution_rows.append(
                {
                    "escenario": scenario,
                    "variable": variable,
                    "media": frame[variable].mean(),
                    "mediana": frame[variable].median(),
                    "p95": frame[variable].quantile(0.95),
                    "máximo": frame[variable].max(),
                }
            )
    distribution = pd.DataFrame(distribution_rows)
    display(distribution.round(3))

    class_rows = []
    for scenario, frame in [("A", df_a), ("B", df_b)]:
        for label, group in frame.groupby(target, sort=True):
            for variable in vars_num:
                class_rows.append(
                    {
                        "escenario": scenario,
                        "clase": int(label),
                        "variable": variable,
                        "media": group[variable].mean(),
                        "mediana": group[variable].median(),
                    }
                )
    display(pd.DataFrame(class_rows).round(3))

    dept_rows = []
    for scenario, frame in [("A", df_a), ("B", df_b)]:
        grouped = frame.groupby("departamento", observed=False)[target].agg(["size", "mean"])
        for department, row in grouped.iterrows():
            dept_rows.append(
                {
                    "escenario": scenario,
                    "departamento": department,
                    "registros": int(row["size"]),
                    "tasa_positiva": row["mean"],
                }
            )
    department_rates = pd.DataFrame(dept_rows)
    display(department_rates.pivot(index="departamento", columns="escenario", values="tasa_positiva").round(4))

    correlation_rows = []
    for scenario, frame in [("A", df_a), ("B", df_b)]:
        corr = frame[vars_num + [target]].corr(numeric_only=True)[target]
        correlation_rows.extend(
            {"escenario": scenario, "variable": variable, "correlación_objetivo": corr[variable]}
            for variable in vars_num
        )
    correlation = pd.DataFrame(correlation_rows)
    display(correlation.pivot(index="variable", columns="escenario", values="correlación_objetivo").round(4))

    long_rain = pd.concat(
        [
            frame.assign(escenario=scenario)[["escenario"] + rain]
            .melt(id_vars="escenario", var_name="variable", value_name="mm")
            for scenario, frame in [("A", df_a), ("B", df_b)]
        ],
        ignore_index=True,
    )
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, variable in zip(axes, rain):
        upper = max(df_a[variable].max(), df_b[variable].max())
        bins = np.linspace(0, upper * 1.01, 41)
        sns.histplot(
            data=long_rain[long_rain.variable == variable],
            x="mm", hue="escenario", bins=bins, stat="density",
            common_norm=False, element="step", ax=ax,
        )
        ax.set_title(variable)
        ax.set_xlabel("Precipitación (mm)")
    fig.suptitle("Distribuciones de lluvia A/B · mismas unidades y límites")
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, (scenario, frame) in zip(axes, [("A", df_a), ("B", df_b)]):
        corr = frame[vars_num + [target]].corr(numeric_only=True)
        sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", ax=ax)
        ax.set_title(f"Escenario {scenario}")
    fig.suptitle("Correlaciones descriptivas A/B · escala común")
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(
        data=department_rates, x="departamento", y="tasa_positiva", hue="escenario",
        errorbar=None, ax=ax,
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Tasa sintética de etiquetas positivas")
    ax.set_title("Tasa descriptiva por departamento · escala común")
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.show()

    X_b = df_b.drop(columns=[target] + excluded)
    y_b = df_b[target].astype(int)
    assert set(X_b.columns) == set(vars_num + vars_cat)
    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
        X_b, y_b, test_size=0.20, random_state=random_state, stratify=y_b
    )
    metrics_rows = []
    cv_rows = []
    split_rows = []
    fitted_b = {}

    def save_a_metrics(name: str) -> None:
        row = _test_metrics(modelos_a[name], X_test_a, y_test_a, "A")
        row["modelo"] = name
        metrics_rows.append(row)
        cm = confusion_matrix(y_test_a, modelos_a[name].predict(X_test_a), labels=[0, 1])
        train_ids = df_a.loc[X_train_a.index, "id_registro"]
        test_ids = df_a.loc[X_test_a.index, "id_registro"]
        split_rows.append(
            {
                "escenario": "A", "modelo": name,
                "dataset_sha256": hash_a,
                "semilla_split": random_state,
                "train_n": len(train_ids), "test_n": len(test_ids),
                "train_ids_sha256": _ids_sha256(train_ids),
                "test_ids_sha256": _ids_sha256(test_ids),
                "TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
                "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
            }
        )
        for metric, (mean, std) in resultados_cv_a[name].items():
            cv_rows.append({"escenario": "A", "modelo": name, "métrica": metric, "media_cv": mean, "std_cv": std})

    def score_b(model_name: str, template) -> None:
        pipeline = clone(template)
        scores = cross_validate(
            clone(template), X_train_b, y_train_b, cv=cv, scoring=scoring,
            return_train_score=False, n_jobs=-1,
        )
        for metric in scoring:
            cv_rows.append(
                {
                    "escenario": "B", "modelo": model_name, "métrica": metric,
                    "media_cv": scores[f"test_{metric}"].mean(),
                    "std_cv": scores[f"test_{metric}"].std(ddof=1),
                }
            )
        pipeline.fit(X_train_b, y_train_b)
        fitted_b[model_name] = pipeline
        metrics = _test_metrics(pipeline, X_test_b, y_test_b, "B")
        metrics["modelo"] = model_name
        metrics_rows.append(metrics)
        train_ids = df_b.loc[X_train_b.index, "id_registro"]
        test_ids = df_b.loc[X_test_b.index, "id_registro"]
        cm = confusion_matrix(y_test_b, pipeline.predict(X_test_b), labels=[0, 1])
        split_rows.append(
            {
                "escenario": "B", "modelo": model_name,
                "dataset_sha256": hash_b,
                "semilla_split": random_state,
                "train_n": len(train_ids), "test_n": len(test_ids),
                "train_ids_sha256": _ids_sha256(train_ids),
                "test_ids_sha256": _ids_sha256(test_ids),
                "TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
                "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
            }
        )

    for model_name, template in modelos_a.items():
        save_a_metrics(model_name)
        score_b(model_name, template)

    test_metrics = pd.DataFrame(metrics_rows).set_index(["escenario", "modelo"])
    cv_metrics = pd.DataFrame(cv_rows)
    split_manifest = pd.DataFrame(split_rows)
    display(test_metrics.round(4))
    display(cv_metrics.pivot(index=["escenario", "métrica"], columns="modelo", values="media_cv").round(4))
    display(cv_metrics.pivot(index=["escenario", "métrica"], columns="modelo", values="std_cv").round(4))
    display(split_manifest)

    sensitivity_rows = []
    critical = [
        "precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm",
        "pendiente_grados", "humedad_pct",
    ]
    for scenario, frame_train, frame_test, fitted in [
        ("A", X_train_a, X_test_a, modelos_a),
        ("B", X_train_b, X_test_b, fitted_b),
    ]:
        for model_name, pipeline in fitted.items():
            model_sensitivity = sensitivity_for_model(
                pipeline, frame_train, frame_test, critical
            )
            model_sensitivity.insert(0, "modelo", model_name)
            model_sensitivity.insert(0, "escenario", scenario)
            sensitivity_rows.extend(model_sensitivity.to_dict("records"))
    sensitivity = pd.DataFrame(sensitivity_rows)
    display(sensitivity.round(4))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True)
    for ax, model_name in zip(axes, modelos_a):
        subset = sensitivity[sensitivity.modelo == model_name]
        sns.barplot(
            data=subset, x="variable", y="cambio_medio_probabilidad_validas",
            hue="escenario", errorbar=None, ax=ax,
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(model_name)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=35)
    fig.suptitle("Sensibilidad local A/B · perturbaciones dentro del dominio físico")
    plt.tight_layout()
    plt.show()

    protocol = {
        "seed": random_state,
        "test_size": 0.20,
        "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "predictors": vars_num + vars_cat,
        "excluded": excluded,
        "python": python_version(),
        "pandas": version("pandas"),
        "numpy": version("numpy"),
        "scikit_learn": version("scikit-learn"),
    }
    print("Protocolo e identificadores (hash SHA-256):")
    print(json.dumps({"protocol": protocol, "splits": split_rows}, ensure_ascii=False, indent=2))
    return {
        "df_b": df_b,
        "hash_a": hash_a,
        "hash_b": hash_b,
        "logical_hash_b": _logical_sha256(df_b),
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "split_manifest": split_manifest,
        "department_rates": department_rates,
        "correlations": correlation,
        "distribution": distribution,
        "sensitivity": sensitivity,
        "protocol": protocol,
    }
