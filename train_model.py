"""Entrena Random Forest con preprocesamiento sin fuga entre train y evaluación."""
from __future__ import annotations

import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from preprocesamiento_datos import FEATURES, ID_COLUMN, TARGET, GeoRiskPreprocessor, validate_and_clean_dataset

DATASET = "Dataset_10000_Bolivia_Sintetico_B.csv"
RANDOM_STATE = 42
TEST_SPLIT_ID = "stratified_group_kfold_5_seed_42_fold_0"
DEFAULT_WINSORIZATION = False


def _groups_for_equivalent_records(X: pd.DataFrame) -> np.ndarray:
    stable = X[FEATURES].astype("string").fillna("<MISSING>")
    signatures = stable.astype(str).agg("\x1f".join, axis=1)
    return pd.util.hash_pandas_object(signatures, index=False).astype(str).to_numpy()


def _metrics(y_true: pd.Series, probability: np.ndarray) -> dict[str, Any]:
    prediction = (probability >= 0.5).astype(int)
    matrix = confusion_matrix(y_true, prediction, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1_binario": float(f1_score(y_true, prediction, zero_division=0)),
        "f1_macro": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "brier_score": float(brier_score_loss(y_true, probability)),
        "matriz_confusion_tn_fp_fn_tp": [[tn, fp], [fn, tp]],
        "falsos_positivos": fp, "falsos_negativos": fn,
        "registros_evaluados": int(len(y_true)),
    }


def _new_model() -> RandomForestClassifier:
    # Hiperparámetros existentes preservados según el contrato del PR.
    return RandomForestClassifier(
        n_estimators=100, criterion="gini", max_depth=5,
        min_samples_split=10, random_state=42, class_weight="balanced",
    )


def _fit_candidate(X_train, y_train, X_eval, y_eval, *, winsorize):
    preprocessor = GeoRiskPreprocessor(winsorize=winsorize)
    train_transformed = preprocessor.fit_transform(X_train)
    eval_transformed = preprocessor.transform(X_eval)
    # SMOTE solo ve registros de entrenamiento.
    train_resampled, labels_resampled = SMOTE(
        random_state=42, k_neighbors=5
    ).fit_resample(train_transformed, y_train)
    model = _new_model()
    model.fit(train_resampled, labels_resampled)
    probability = model.predict_proba(eval_transformed)[:, 1]
    return preprocessor, model, _metrics(y_eval, probability)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def entrenar_y_guardar(dataset_path=DATASET, output_dir=".") -> dict[str, Any]:
    dataset_path, output_dir = Path(dataset_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(dataset_path)
    scenario = "B" if dataset_path.stem.endswith("_B") else "A"
    generator_version = "scenario-b-coherent-rain-v1" if scenario == "B" else "original-scenario-a"
    df, quality = validate_and_clean_dataset(
        raw, dataset_path=dataset_path, scenario=scenario, generator_version=generator_version
    )
    if len(df) < 50 or df[TARGET].nunique() != 2:
        raise ValueError("Se requieren al menos 50 registros limpios y ambas etiquetas")

    X, y = df[FEATURES].copy(), df[TARGET].copy()
    groups = _groups_for_equivalent_records(X)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, eval_idx = next(splitter.split(X, y, groups))
    if set(groups[train_idx]) & set(groups[eval_idx]):
        raise RuntimeError("Grupos equivalentes aparecieron en train y evaluación")
    X_train, X_eval = X.iloc[train_idx], X.iloc[eval_idx]
    y_train, y_eval = y.iloc[train_idx], y.iloc[eval_idx]

    # La política sin winsorización se fija antes de mirar el holdout. La segunda
    # corrida es solo un análisis de sensibilidad y no cambia la política servida.
    candidates, fitted = {}, {}
    for winsorize in (False, True):
        transformer, model, metrics = _fit_candidate(
            X_train, y_train, X_eval, y_eval, winsorize=winsorize
        )
        name = "con_winsorizacion_ajustada_en_train" if winsorize else "sin_winsorizacion"
        rain_impact = {}
        for column in ["precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm"]:
            values = pd.to_numeric(X[column], errors="coerce")
            low, high = transformer.quantile_bounds_[column]
            compared = values.clip(lower=low, upper=high) if winsorize else values
            rain_impact[column] = {
                "original_mean": float(values.mean()),
                "original_p95": float(values.quantile(.95)),
                "original_max": float(values.max()),
                "after_train_fitted_bounds_mean": float(compared.mean()),
                "after_train_fitted_bounds_p95": float(compared.quantile(.95)),
                "after_train_fitted_bounds_max": float(compared.max()),
            }
        candidates[name] = {
            "winsorize": winsorize,
            "metricas": metrics,
            "precipitation_distribution_sensitivity": rain_impact,
            "extreme_weekly_rain_rows_original": int((X["precipitacion_7d_mm"] >= 500).sum()),
            "extreme_weekly_rain_rows_after_train_fitted_bounds": int(
                (X["precipitacion_7d_mm"].clip(
                    lower=transformer.quantile_bounds_["precipitacion_7d_mm"][0],
                    upper=transformer.quantile_bounds_["precipitacion_7d_mm"][1]
                ) >= 500).sum()
            ) if winsorize else int((X["precipitacion_7d_mm"] >= 500).sum()),
            "limites_ajustados_en_entrenamiento": {
                key: list(value) for key, value in transformer.quantile_bounds_.items()
            },
        }
        fitted[winsorize] = (transformer, model)

    preprocessor, model = fitted[DEFAULT_WINSORIZATION]
    joblib.dump(model, output_dir / "modelo_deslizamientos.joblib")
    joblib.dump(preprocessor, output_dir / "preprocesador_deslizamientos.joblib")
    joblib.dump(preprocessor.scaler_, output_dir / "scaler.joblib")
    joblib.dump(preprocessor.get_feature_names_out().tolist(), output_dir / "columnas_modelo.joblib")

    labels = {str(k): int(v) for k, v in y.value_counts().sort_index().items()}
    ids = df[ID_COLUMN].astype(int).tolist() if ID_COLUMN in df else list(range(len(df)))
    train_ids = [ids[i] for i in train_idx]
    eval_ids = [ids[i] for i in eval_idx]
    partition = {
        "partition_id": TEST_SPLIT_ID,
        "splitter": "StratifiedGroupKFold(n_splits=5, shuffle=True)",
        "seed": RANDOM_STATE,
        "train_ids": train_ids,
        "evaluation_ids": eval_ids,
        "train_ids_sha256": hashlib.sha256(json.dumps(train_ids).encode()).hexdigest(),
        "evaluation_ids_sha256": hashlib.sha256(json.dumps(eval_ids).encode()).hexdigest(),
        "equivalent_groups_overlap": 0,
    }
    quality["partition"] = {
        "partition_id": TEST_SPLIT_ID,
        "train_records": len(train_idx), "evaluation_records": len(eval_idx),
        "equivalent_groups_overlap": 0,
    }
    quality_path = output_dir / "reporte_calidad_datos.json"
    quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics = candidates["sin_winsorizacion"]["metricas"]
    metrics_report = {
        "scenario": scenario, "dataset_sha256": _sha256(dataset_path),
        "records": len(df), "label_distribution": labels,
        "selected_strategy": "sin_winsorizacion",
        "selection_rule": "Fijada a priori para preservar extremos plausibles; el holdout no se usó para escoger estrategia.",
        "partition_id": TEST_SPLIT_ID,
        "evaluation_metrics": metrics, "winsorization_sensitivity": candidates,
        "training_records": len(train_idx), "evaluation_records": len(eval_idx),
        "equivalent_groups_overlap": 0,
    }
    metrics_path = output_dir / "metricas_evaluacion.json"
    metrics_path.write_text(json.dumps(metrics_report, ensure_ascii=False, indent=2), encoding="utf-8")
    split_path = output_dir / "particion_evaluacion.json"
    split_path.write_text(json.dumps(partition, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "scenario": scenario, "generator_version": generator_version,
        "generator_file": "Dataset_10000_Bolivia_Sintetico_B.py" if scenario == "B" else "Dataset_10000_Bolivia_Sintetico.py",
        "dataset_file": dataset_path.name, "dataset_sha256": _sha256(dataset_path),
        "seed": RANDOM_STATE, "records": len(df),
        "predictor_order": preprocessor.get_feature_names_out().tolist(),
        "label_distribution": labels, "partition_id": TEST_SPLIT_ID,
        "partition_file": split_path.name,
        "preprocessing": {
            "transformer": "GeoRiskPreprocessor", "winsorize": DEFAULT_WINSORIZATION,
            "numeric_medians": preprocessor.numeric_medians_,
            "categorical_modes": preprocessor.categorical_modes_,
            "quantile_bounds": preprocessor.quantile_bounds_,
        },
        "versions": {name: _package_version(name) for name in
                     ["python", "pandas", "numpy", "scikit-learn", "imbalanced-learn"]},
        "artifact_sha256": {
            name: _sha256(output_dir / name) for name in [
                "modelo_deslizamientos.joblib", "preprocesador_deslizamientos.joblib",
                "scaler.joblib", "columnas_modelo.joblib",
            ]
        },
        "metrics_file": metrics_path.name, "quality_report_file": quality_path.name,
    }
    (output_dir / "manifiesto_entrenamiento.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics.update({
        "criterio": model.criterion, "max_depth": model.max_depth,
        "winsorize": DEFAULT_WINSORIZATION, "records_before": quality["registros_originales"],
        "records_after": quality["registros_finales"], "scenario": scenario,
    })
    print(
        f"Random Forest escenario {scenario}: accuracy={metrics['accuracy']:.4f}, "
        f"F1 macro={metrics['f1_macro']:.4f}, F1 binario={metrics['f1_binario']:.4f}, "
        f"recall={metrics['recall']:.4f}, falsos_negativos={metrics['falsos_negativos']}"
    )
    return metrics


if __name__ == "__main__":
    dataset = Path(DATASET)
    if not dataset.exists():
        dataset = Path("Dataset_10000_Bolivia_Sintetico.csv")
    entrenar_y_guardar(dataset)
