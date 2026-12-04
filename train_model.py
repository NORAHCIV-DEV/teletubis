"""Entrena Random Forest con preprocesamiento sin fuga entre train y evaluación."""
from __future__ import annotations

import hashlib
import argparse
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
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

from preprocesamiento_datos import (
    FEATURES, ID_COLUMN, TARGET, GeoRiskPreprocessor, logical_csv_sha256,
    validate_and_clean_dataset, verify_scenario_dataset,
)

DATASET_FILES = {
    "A": "Dataset_10000_Bolivia_Sintetico.csv",
    "B": "Dataset_10000_Bolivia_Sintetico_B.csv",
}
ARTIFACT_FILES = (
    "modelo_deslizamientos.joblib", "preprocesador_deslizamientos.joblib",
    "scaler.joblib", "columnas_modelo.joblib",
)
REPORT_FILES = (
    "reporte_calidad_datos.json", "metricas_evaluacion.json",
    "particion_evaluacion.json", "manifiesto_entrenamiento.json",
)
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


def entrenar_y_guardar(dataset_path=None, output_dir=".", *, scenario: str) -> dict[str, Any]:
    if dataset_path is None:
        dataset_path = Path(__file__).resolve().parent / DATASET_FILES.get(scenario, "")
    dataset_path, output_dir = Path(dataset_path), Path(output_dir)
    if scenario not in {"A", "B"}:
        raise ValueError("Indica scenario='A' o scenario='B'; la selección automática está desactivada.")
    generator_manifest = verify_scenario_dataset(dataset_path, scenario)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(dataset_path)
    if generator_manifest is not None:
        if int(generator_manifest.get("records", -1)) != len(raw):
            raise ValueError("El número de filas del CSV no coincide con el manifiesto del escenario B.")
        if generator_manifest.get("columns") != raw.columns.tolist():
            raise ValueError("El orden o esquema de columnas no coincide con el manifiesto B.")
        raw_labels = {str(k): int(v) for k, v in raw[TARGET].value_counts().sort_index().items()}
        if generator_manifest.get("label_distribution") != raw_labels:
            raise ValueError("La distribución de etiquetas del CSV no coincide con el manifiesto B.")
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

    artifact_hashes = {name: _sha256(output_dir / name) for name in ARTIFACT_FILES}
    dataset_sha256 = _sha256(dataset_path)
    dataset_logical_sha = logical_csv_sha256(dataset_path)
    run_identity = {
        "dataset_sha256": dataset_sha256,
        "dataset_logical_sha256": dataset_logical_sha,
        "partition_id": TEST_SPLIT_ID,
        "predictor_order": preprocessor.get_feature_names_out().tolist(),
        "artifact_sha256": artifact_hashes,
    }
    artifact_set_id = hashlib.sha256(
        json.dumps(run_identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    partition["artifact_set_id"] = artifact_set_id
    metrics = candidates["sin_winsorizacion"]["metricas"]
    metrics_report = {
        "artifact_set_id": artifact_set_id,
        "scenario": scenario, "dataset_sha256": dataset_sha256,
        "dataset_logical_sha256": dataset_logical_sha,
        "predictor_order": preprocessor.get_feature_names_out().tolist(),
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
        "artifact_schema_version": 2,
        "artifact_set_id": artifact_set_id,
        "scenario": scenario, "generator_version": generator_version,
        "generator_file": "Dataset_10000_Bolivia_Sintetico_B.py" if scenario == "B" else "Dataset_10000_Bolivia_Sintetico.py",
        "dataset_file": dataset_path.name, "dataset_sha256": dataset_sha256,
        "dataset_logical_sha256": dataset_logical_sha,
        "generator_manifest_sha256": _sha256(dataset_path.parent / "manifest_scenario_b.json")
        if generator_manifest is not None else None,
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
        "versions": {"python": platform.python_version(), **{
            name: _package_version(name) for name in
            ["pandas", "numpy", "scikit-learn", "imbalanced-learn"]
        }},
        "artifact_sha256": artifact_hashes,
        "metrics_sha256": _sha256(metrics_path),
        "partition_sha256": _sha256(split_path),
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


def _cli_paths(root: Path, scenario: str, dataset_arg: Path | None, *, use_artifacts_dir: bool):
    """Confina la CLI al proyecto sin restringir la API Python de confianza."""
    dataset = root / DATASET_FILES[scenario]
    if dataset_arg is not None:
        dataset = dataset_arg if dataset_arg.is_absolute() else root / dataset_arg
    dataset = dataset.resolve()
    if not dataset.is_relative_to(root) or dataset.suffix.lower() != ".csv":
        raise ValueError("--dataset debe ser un CSV dentro del directorio del proyecto.")
    if scenario == "B":
        manifest = dataset.parent / "manifest_scenario_b.json"
        if not manifest.resolve().is_relative_to(root):
            raise ValueError("El manifiesto del escenario B debe estar dentro del proyecto.")

    # Nunca se concatena un nombre de destino proporcionado por la CLI.
    output = root / "artifacts" if use_artifacts_dir else root
    if output.is_symlink() or any(
        (output / name).is_symlink() for name in (*ARTIFACT_FILES, *REPORT_FILES)
    ):
        raise ValueError("No se permiten enlaces simbólicos como destinos del entrenamiento.")
    return dataset, output


def main():
    parser = argparse.ArgumentParser(description="Entrena Random Forest para un escenario explícito.")
    parser.add_argument("--scenario", choices=["A", "B"], required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output-dir", choices=(".", "artifacts"), default=".")
    args = parser.parse_args()
    try:
        dataset, output = _cli_paths(
            Path(__file__).resolve().parent, args.scenario, args.dataset,
            use_artifacts_dir=args.output_dir == "artifacts",
        )
    except ValueError as exc:
        parser.error(str(exc))
    entrenar_y_guardar(dataset, output, scenario=args.scenario)


if __name__ == "__main__":
    main()
