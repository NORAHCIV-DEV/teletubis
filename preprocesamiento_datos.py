"""Integridad del dataset y transformadores ajustados exclusivamente en train."""
from __future__ import annotations

import hashlib
import argparse
import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm",
    "pendiente_grados", "elevacion_m", "humedad_pct",
]
CATEGORICAL_FEATURES = ["departamento", "tipo_suelo", "geologia"]
FEATURES = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
TARGET = "deslizamiento_ocurrido"
ID_COLUMN = "id_registro"
REQUIRED = [*FEATURES, TARGET]
NUMERIC_LIMITS = {
    "precipitacion_24h_mm": (0.0, 10_000.0),
    "precipitacion_3d_mm": (0.0, 20_000.0),
    "precipitacion_7d_mm": (0.0, 30_000.0),
    "pendiente_grados": (0.0, 90.0),
    "elevacion_m": (0.0, 9_000.0),
    "humedad_pct": (0.0, 100.0),
    "indice_riesgo_deslizamiento": (0.0, 100.0),
}
CATEGORY_VALUES = {
    "departamento": ["Cochabamba", "Chuquisaca", "La Paz", "Oruro", "Potosi", "Tarija"],
    "tipo_suelo": ["Arenoso", "Arcilloso", "Franco", "Limoso"],
    "geologia": ["Metamórfica", "Sedimentaria", "Ígnea"],
}
# Referencias estables para que el vector de inferencia tenga un esquema fijo.
CATEGORY_BASE = {
    "departamento": "Chuquisaca",
    "tipo_suelo": "Arcilloso",
    "geologia": "Metamórfica",
}


def _fold(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value).strip().casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(text.split())


_CATEGORY_LOOKUP = {
    column: {_fold(value): value for value in values}
    for column, values in CATEGORY_VALUES.items()
}
_CATEGORY_ALIASES = {
    "departamento": {"potosi": "Potosi"},
    "tipo_suelo": {
        "suelo arenoso": "Arenoso", "suelo arcilloso": "Arcilloso",
        "suelo franco": "Franco", "suelo limoso": "Limoso",
    },
    "geologia": {},
}


class DataIntegrityError(ValueError):
    """El dataset contiene identificadores contradictorios o no recuperables."""


def normalize_category(value: Any, column: str, *, unknown_as_missing: bool = False) -> str | float:
    if pd.isna(value) or not str(value).strip():
        return np.nan
    folded = _fold(value)
    canonical = _CATEGORY_ALIASES.get(column, {}).get(folded)
    canonical = canonical or _CATEGORY_LOOKUP.get(column, {}).get(folded)
    if canonical is None:
        if unknown_as_missing:
            return np.nan
        raise ValueError(f"Categoría no reconocida para {column}: {value!r}")
    return canonical


def _rainfall_inconsistency(frame: pd.DataFrame) -> dict[str, Any]:
    cols = ["precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm"]
    if not set(cols).issubset(frame.columns):
        return {"filas_24h_mayor_3d": 0, "filas_3d_mayor_7d": 0,
                "filas_incoherentes": 0, "porcentaje_incoherente": 0.0}
    rain = frame[cols].apply(pd.to_numeric, errors="coerce")
    first = rain[cols[0]] > rain[cols[1]]
    second = rain[cols[1]] > rain[cols[2]]
    affected = first | second
    denominator = int(rain.notna().all(axis=1).sum())
    return {
        "filas_24h_mayor_3d": int(first.sum()),
        "filas_3d_mayor_7d": int(second.sum()),
        "filas_incoherentes": int(affected.sum()),
        "porcentaje_incoherente": round(100 * int(affected.sum()) / denominator, 4)
        if denominator else 0.0,
        "registros_completos_evaluados": denominator,
    }


def _iqr_report(frame: pd.DataFrame) -> dict[str, Any]:
    counts: dict[str, int] = {}
    row_masks = []
    for column in NUMERIC_FEATURES:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid = values.dropna()
        if valid.empty:
            counts[column] = 0
            continue
        q1, q3 = valid.quantile([0.25, 0.75])
        spread = q3 - q1
        mask = ((values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)).fillna(False)
        counts[column] = int(mask.sum())
        row_masks.append(mask)
    affected_rows = int(pd.concat(row_masks, axis=1).any(axis=1).sum()) if row_masks else 0
    return {"valores_por_columna": counts,
            "valores_atipicos_detectados": int(sum(counts.values())),
            "filas_afectadas": affected_rows}


def validate_and_clean_dataset(
    frame: pd.DataFrame,
    *,
    dataset_path: Path | None = None,
    scenario: str = "A",
    generator_version: str = "original",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aplica solo reglas deterministas; no aprende medianas, modas ni percentiles."""
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {', '.join(missing)}")
    data = frame.copy()
    original_count = len(data)
    before_incoherence = _rainfall_inconsistency(data)
    before_iqr = _iqr_report(data)
    original_nulls = {str(col): int(count) for col, count in data.isna().sum().items() if count}

    numeric_candidates = [column for column in NUMERIC_LIMITS if column in data] + [TARGET]
    if ID_COLUMN in data:
        numeric_candidates.append(ID_COLUMN)
    modified_indexes: set[Any] = set()
    non_numeric: dict[str, int] = {}
    infinities: dict[str, int] = {}
    out_of_range: dict[str, int] = {}
    for column in numeric_candidates:
        raw = data[column]
        numeric = pd.to_numeric(raw, errors="coerce")
        non_numeric_mask = raw.notna() & numeric.isna()
        infinite_mask = pd.Series(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)), index=data.index)
        non_numeric[column] = int(non_numeric_mask.sum())
        infinities[column] = int(infinite_mask.sum())
        if column != TARGET:
            modified_indexes.update(data.index[non_numeric_mask | infinite_mask].tolist())
        data[column] = numeric.replace([np.inf, -np.inf], np.nan)
        if column in NUMERIC_LIMITS:
            low, high = NUMERIC_LIMITS[column]
            invalid = ~data[column].between(low, high)
            out_of_range[column] = int(invalid.fillna(False).sum())
            modified_indexes.update(data.index[invalid.fillna(False)].tolist())
            data.loc[invalid, column] = np.nan

    invalid_id = pd.Series(False, index=data.index)
    if ID_COLUMN in data:
        ids = data[ID_COLUMN]
        invalid_id = ids.isna() | (ids <= 0) | (ids % 1 != 0)
        invalid_id_count = int(invalid_id.sum())
        modified_indexes.update(data.index[invalid_id].tolist())
        data = data.loc[~invalid_id].copy()
    else:
        invalid_id_count = 0

    # Los duplicados exactos son redundantes incluso en datasets de prueba sin ID.
    exact_duplicates = int(data.duplicated(keep="first").sum())
    data = data.drop_duplicates(keep="first").copy()

    id_duplicate_count = 0
    conflicting_ids: list[str] = []
    contradictory_label_ids: list[str] = []
    if ID_COLUMN in data:
        duplicate_ids = data.loc[data[ID_COLUMN].duplicated(keep=False), ID_COLUMN]
        id_duplicate_count = int(duplicate_ids.nunique())
        for identifier, rows in data[data[ID_COLUMN].isin(duplicate_ids)].groupby(ID_COLUMN, sort=False):
            conflicting_ids.append(str(identifier))
            if rows[TARGET].nunique(dropna=False) > 1:
                contradictory_label_ids.append(str(identifier))
        # No escoger arbitrariamente una versión. Se excluyen y quedan cuantificados.
        data = data.loc[~data[ID_COLUMN].isin(duplicate_ids)].copy()

    # Count label defects against the original rows, before any other exclusion.
    raw_labels = pd.to_numeric(frame[TARGET], errors="coerce")
    raw_label_fractional = raw_labels.notna() & raw_labels.between(0, 1, inclusive="neither")
    invalid_label_reasons: dict[str, int] = {
        "faltante": int(frame[TARGET].isna().sum()),
        "no_numerica": int((frame[TARGET].notna() & raw_labels.isna()).sum()),
        "infinita": int(np.isinf(raw_labels.to_numpy(dtype=float, na_value=np.nan)).sum()),
        "fraccionaria": int(raw_label_fractional.sum()),
        "fuera_de_0_1": int((raw_labels.notna() & ~raw_labels.isin([0, 1]) & ~raw_label_fractional).sum()),
    }
    labels = data[TARGET]
    valid_label = labels.isin([0, 1])
    invalid_label_count = int((~raw_labels.isin([0, 1])).sum())
    data = data.loc[valid_label].copy()
    data[TARGET] = data[TARGET].astype(int)

    category_changes: dict[str, int] = {}
    category_unknowns: dict[str, int] = {}
    for column in CATEGORICAL_FEATURES:
        original_values = data[column].copy()
        normalized = original_values.map(lambda value: normalize_category(value, column, unknown_as_missing=True))
        category_changes[column] = int((original_values.notna() & normalized.notna() &
                                        original_values.astype(str).ne(normalized.astype(str))).sum())
        unknown_mask = original_values.notna() & original_values.astype(str).str.strip().ne("") & normalized.isna()
        category_unknowns[column] = int(unknown_mask.sum())
        changed = (original_values.isna() | original_values.astype(str).str.strip().eq("") |
                   original_values.astype(str).ne(normalized.astype(str)))
        modified_indexes.update(data.index[changed.fillna(True)].tolist())
        data[column] = normalized

    # Unknown/empty categories are treated as missing and imputed after the split.
    model_data = data[[*FEATURES, TARGET] + ([ID_COLUMN] if ID_COLUMN in data else [])].copy()
    model_data.reset_index(drop=True, inplace=True)
    after_incoherence = _rainfall_inconsistency(model_data)
    after_iqr = _iqr_report(model_data)
    hash_value = None
    if dataset_path and Path(dataset_path).exists():
        hash_value = hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest()
    elif dataset_path is None:
        hash_value = hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()
    valid_records = len(model_data)
    report = {
        "scenario": scenario,
        "generator_version": generator_version,
        "dataset_sha256": hash_value,
        "registros_originales": original_count,
        "registros_finales": valid_records,
        "filas_eliminadas": original_count - valid_records,
        "nulos_originales_por_columna": original_nulls,
        "no_numericos_por_columna": non_numeric,
        "infinitos_por_columna": infinities,
        "fuera_de_rango_por_columna": out_of_range,
        "duplicados_exactos_eliminados": exact_duplicates,
        "ids_invalidos_eliminados": invalid_id_count,
        "ids_repetidos_excluidos": id_duplicate_count,
        "ids_contradictorios": conflicting_ids,
        "ids_con_etiquetas_contradictorias": contradictory_label_ids,
        "etiquetas_invalidas_excluidas": invalid_label_count,
        "detalle_etiquetas_invalidas": invalid_label_reasons,
        "categorias_normalizadas_por_columna": category_changes,
        "categorias_desconocidas_convertidas_a_faltantes": category_unknowns,
        "coherencia_precipitaciones_antes": before_incoherence,
        "coherencia_precipitaciones_despues_integridad": after_incoherence,
        "atipicos_iqr_antes": before_iqr,
        "atipicos_iqr_despues_integridad": after_iqr,
        "eventos_extremos_plausibles": {
            "criterio": "precipitacion_7d_mm >= 500 mm; indicador descriptivo, no regla de exclusión",
            "cantidad": int((pd.to_numeric(model_data["precipitacion_7d_mm"], errors="coerce") >= 500).sum()),
            "preservados_por_integridad": True,
        },
        "filas_con_algun_valor_corregible": len(modified_indexes),
        "nota": "La integridad no ajusta estadísticas. Imputadores, codificador, scaler y límites opcionales se ajustan solo con X_train.",
    }
    return model_data, report


class GeoRiskPreprocessor(BaseEstimator, TransformerMixin):
    """Imputa, codifica y escala. fit() aprende exclusivamente de los datos recibidos."""

    def __init__(self, winsorize: bool = False, lower_quantile: float = 0.01,
                 upper_quantile: float = 0.99):
        self.winsorize = winsorize
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def _normalize_frame(self, X: pd.DataFrame, *, strict_unknown: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=FEATURES)
        missing = sorted(set(FEATURES) - set(X.columns))
        if missing:
            raise ValueError(f"Faltan columnas requeridas: {', '.join(missing)}")
        numeric = pd.DataFrame(index=X.index)
        for column in NUMERIC_FEATURES:
            values = pd.to_numeric(X[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            low, high = NUMERIC_LIMITS[column]
            numeric[column] = values.where(values.between(low, high))
        categorical = pd.DataFrame(index=X.index)
        for column in CATEGORICAL_FEATURES:
            categorical[column] = X[column].map(
                lambda value: normalize_category(value, column, unknown_as_missing=not strict_unknown)
            )
        return numeric, categorical

    def fit(self, X: pd.DataFrame, y: Any = None):
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("Los cuantiles deben cumplir 0 <= lower < upper <= 1")
        numeric, categorical = self._normalize_frame(X, strict_unknown=False)
        self.numeric_medians_ = {}
        self.quantile_bounds_ = {}
        for column in NUMERIC_FEATURES:
            valid = numeric[column].dropna()
            if valid.empty:
                raise ValueError(f"No hay valores válidos en entrenamiento para {column}")
            self.numeric_medians_[column] = float(valid.median())
            if self.winsorize:
                self.quantile_bounds_[column] = tuple(
                    float(value) for value in valid.quantile([self.lower_quantile, self.upper_quantile])
                )
            else:
                self.quantile_bounds_[column] = (None, None)
        self.categorical_modes_ = {}
        for column in CATEGORICAL_FEATURES:
            modes = categorical[column].mode(dropna=True)
            if modes.empty:
                raise ValueError(f"No hay categorías válidas en entrenamiento para {column}")
            self.categorical_modes_[column] = str(modes.iloc[0])
            categorical[column] = categorical[column].fillna(self.categorical_modes_[column])
        numeric = self._impute_numeric(numeric, apply_clip=True)
        self.encoder_ = OneHotEncoder(
            categories=[CATEGORY_VALUES[column] for column in CATEGORICAL_FEATURES],
            drop=[CATEGORY_BASE[column] for column in CATEGORICAL_FEATURES],
            handle_unknown="error", sparse_output=False,
        )
        encoded = self.encoder_.fit_transform(categorical[CATEGORICAL_FEATURES])
        combined = np.column_stack([numeric[NUMERIC_FEATURES].to_numpy(dtype=float), encoded])
        self.scaler_ = StandardScaler().fit(combined)
        self.feature_names_ = [*NUMERIC_FEATURES, *self.encoder_.get_feature_names_out(CATEGORICAL_FEATURES).tolist()]
        self.n_features_in_ = len(FEATURES)
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        return self

    def _impute_numeric(self, numeric: pd.DataFrame, *, apply_clip: bool) -> pd.DataFrame:
        result = numeric.copy()
        for column in NUMERIC_FEATURES:
            low, high = self.quantile_bounds_[column]
            if apply_clip and self.winsorize:
                result[column] = result[column].clip(lower=low, upper=high)
            result[column] = result[column].fillna(self.numeric_medians_[column])
        return result

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "scaler_"):
            raise RuntimeError("GeoRiskPreprocessor debe ajustarse con fit antes de transform")
        numeric, categorical = self._normalize_frame(X, strict_unknown=True)
        numeric = self._impute_numeric(numeric, apply_clip=True)
        for column in CATEGORICAL_FEATURES:
            categorical[column] = categorical[column].fillna(self.categorical_modes_[column])
        encoded = self.encoder_.transform(categorical[CATEGORICAL_FEATURES])
        combined = np.column_stack([numeric[NUMERIC_FEATURES].to_numpy(dtype=float), encoded])
        return self.scaler_.transform(combined)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if not hasattr(self, "feature_names_"):
            raise RuntimeError("GeoRiskPreprocessor debe ajustarse antes de consultar las columnas")
        return np.asarray(self.feature_names_, dtype=object)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logical_csv_sha256(path: Path) -> str:
    """Firma estable del CSV UTF-8, independiente de LF o CRLF."""
    normalized = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def verify_scenario_dataset(input_path: Path, scenario: str) -> dict[str, Any] | None:
    """Verifica el manifiesto de B; A requiere selección explícita por CLI."""
    if scenario not in {"A", "B"}:
        raise ValueError("El escenario debe ser A o B explícitamente.")
    if not input_path.exists():
        generation = "python Dataset_10000_Bolivia_Sintetico_B.py" if scenario == "B" else "python Dataset_10000_Bolivia_Sintetico.py"
        raise FileNotFoundError(f"No existe el dataset del escenario {scenario}: {input_path}. Genéralo con {generation}")
    if scenario == "A":
        sidecar = input_path.parent / "manifest_scenario_b.json"
        if sidecar.is_file():
            manifest = json.loads(sidecar.read_text(encoding="utf-8"))
            if manifest.get("dataset_file") == input_path.name and manifest.get("scenario") == "B":
                raise ValueError("El manifiesto identifica este archivo como escenario B, pero se solicitó A.")
        return None
    sidecar = input_path.parent / "manifest_scenario_b.json"
    if not sidecar.exists():
        raise FileNotFoundError(
            f"Falta {sidecar.name}; vuelve a generar B con python Dataset_10000_Bolivia_Sintetico_B.py"
        )
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    if manifest.get("scenario") != "B" or manifest.get("dataset_file") != input_path.name:
        raise ValueError("El manifiesto del dataset no identifica el escenario B solicitado.")
    physical = sha256_file(input_path)
    logical = logical_csv_sha256(input_path)
    expected_physical = manifest.get("dataset_sha256")
    expected_logical = manifest.get("dataset_logical_sha256", expected_physical)
    if physical != expected_physical and logical != expected_logical:
        raise ValueError("El CSV B no coincide con los hashes físico ni lógico del manifiesto.")
    return manifest


def preprocess_file(input_path: Path, output_path: Path, report_path: Path,
                    *, scenario: str) -> dict[str, Any]:
    generator_manifest = verify_scenario_dataset(input_path, scenario)
    raw = pd.read_csv(input_path)
    generator = "scenario-b-coherent-rain-v1" if scenario == "B" else "original-scenario-a"
    cleaned, report = validate_and_clean_dataset(
        raw, dataset_path=input_path, scenario=scenario, generator_version=generator
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        cleaned.to_csv(handle, index=False, lineterminator="\n")
    report["dataset_logical_sha256"] = logical_csv_sha256(input_path)
    if generator_manifest is not None:
        report["generator_manifest_sha256"] = sha256_file(
            input_path.parent / "manifest_scenario_b.json"
        )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Validación determinista y reporte del dataset")
    parser.add_argument("--scenario", choices=["A", "B"], required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    scenario = args.scenario
    source = args.input or root / (
        "Dataset_10000_Bolivia_Sintetico_B.csv" if scenario == "B"
        else "Dataset_10000_Bolivia_Sintetico.csv"
    )
    suffix = "_B" if scenario == "B" else ""
    destination = args.output or root / f"Dataset_10000_Bolivia_Sintetico{suffix}_limpio.csv"
    report_path = args.report or root / f"reporte_calidad_datos{suffix}.json"
    report = preprocess_file(source, destination, report_path, scenario=scenario)
    print(json.dumps({key: report[key] for key in (
        "scenario", "registros_originales", "registros_finales", "filas_eliminadas",
        "coherencia_precipitaciones_antes", "coherencia_precipitaciones_despues_integridad",
        "atipicos_iqr_antes", "eventos_extremos_plausibles",
    )}, ensure_ascii=False, indent=2))
