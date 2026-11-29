"""Limpieza, validacion y diagnostico reproducible del dataset GeoRisk AI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NUMERIC_LIMITS = {
    "precipitacion_24h_mm": (0, 10_000),
    "precipitacion_3d_mm": (0, 20_000),
    "precipitacion_7d_mm": (0, 30_000),
    "pendiente_grados": (0, 90),
    "elevacion_m": (0, 9_000),
    "humedad_pct": (0, 100),
    "indice_riesgo_deslizamiento": (0, 100),
    "deslizamiento_ocurrido": (0, 1),
}
PREDICTORS = [
    "precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm",
    "pendiente_grados", "elevacion_m", "humedad_pct",
]
CATEGORICAL = ["departamento", "tipo_suelo", "geologia"]
REQUIRED = [*CATEGORICAL, *PREDICTORS, "deslizamiento_ocurrido"]


def _outlier_counts(frame: pd.DataFrame) -> dict[str, int]:
    result = {}
    for column in PREDICTORS:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            result[column] = 0
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        result[column] = int(((values < q1 - 1.5 * spread) |
                              (values > q3 + 1.5 * spread)).sum())
    return result


def quality_report(frame: pd.DataFrame) -> dict[str, Any]:
    """Resume faltantes, duplicados, rangos inválidos y atípicos IQR."""
    missing = sorted(set(REQUIRED) - set(frame.columns))
    return {
        "registros": int(len(frame)),
        "columnas": int(len(frame.columns)),
        "nulos_por_columna": {str(k): int(v) for k, v in
                              frame.isna().sum().items() if int(v)},
        "nulos_totales": int(frame.isna().sum().sum()),
        "filas_duplicadas": int(frame.duplicated().sum()),
        "ids_duplicados": int(frame["id_registro"].duplicated().sum())
        if "id_registro" in frame else 0,
        "valores_atipicos_iqr": _outlier_counts(frame),
        "valores_fuera_de_rango": {
            col: int(((pd.to_numeric(frame[col], errors="coerce") < low) |
                      (pd.to_numeric(frame[col], errors="coerce") > high)).sum())
            for col, (low, high) in NUMERIC_LIMITS.items() if col in frame
        },
        "columnas_requeridas_ausentes": missing,
    }


def clean_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Corrige tipos/rangos, faltantes, duplicados y limita atípicos extremos.

    Los valores plausibles extremos se conservan; para los predictores se aplica
    winsorización 1%-99% a fin de reducir su influencia sin eliminar filas.
    """
    missing_columns = sorted(set(REQUIRED) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Faltan columnas requeridas: {', '.join(missing_columns)}")
    data = frame.copy()
    before = quality_report(data)

    numeric_columns = [column for column in ["id_registro", *NUMERIC_LIMITS]
                       if column in data]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    for column, (low, high) in NUMERIC_LIMITS.items():
        if column not in data:
            continue
        data.loc[~data[column].between(low, high), column] = np.nan

    # Estandariza espacios y variantes de escritura en campos categóricos.
    aliases = {
        "departamento": {"potosí": "Potosi", "santa cruz ": "Santa Cruz"},
        "tipo_suelo": {},
        "geologia": {"ignea": "Ígnea", "ígnea": "Ígnea",
                     "metamorfica": "Metamórfica", "sedimentaria": "Sedimentaria"},
    }
    for column in CATEGORICAL:
        values = data[column].astype("string").str.strip()
        folded = values.str.casefold()
        data[column] = folded.map(aliases[column]).fillna(values)
        data.loc[data[column].eq("<NA>"), column] = np.nan

    # Un ID ausente no se puede imputar con sentido; repetidos conservan el primero.
    if "id_registro" in data:
        data = data.dropna(subset=["id_registro"])
    if "id_registro" in data:
        data = data.drop_duplicates()
        data = data.drop_duplicates(subset=["id_registro"], keep="first")
    for column in NUMERIC_LIMITS:
        if column not in data:
            continue
        if column != "deslizamiento_ocurrido":
            median = data[column].median()
            data[column] = data[column].fillna(median if pd.notna(median) else 0)
    # Etiquetas inválidas no tienen imputación semántica: se excluyen esas filas.
    data = data.dropna(subset=["deslizamiento_ocurrido"])
    data["deslizamiento_ocurrido"] = data["deslizamiento_ocurrido"].astype(int)
    for column in CATEGORICAL:
        mode = data[column].mode(dropna=True)
        data[column] = data[column].fillna(mode.iloc[0] if not mode.empty else "Desconocido")

    for column in PREDICTORS:
        lower, upper = data[column].quantile([0.01, 0.99])
        data[column] = data[column].clip(lower=lower, upper=upper)

    data.reset_index(drop=True, inplace=True)
    after = quality_report(data)
    report = {
        "antes": before,
        "despues": after,
        "cambios": {
            "filas_eliminadas": int(before["registros"] - after["registros"]),
            "nulos_resueltos": int(before["nulos_totales"] - after["nulos_totales"]),
            "filas_duplicadas_resueltas": before["filas_duplicadas"],
            "outliers_iqr_antes": int(sum(before["valores_atipicos_iqr"].values())),
            "outliers_iqr_despues": int(sum(after["valores_atipicos_iqr"].values())),
        },
    }
    return data, report


def preprocess_file(input_path: Path, output_path: Path,
                    report_path: Path | None = None) -> dict[str, Any]:
    source = pd.read_csv(input_path)
    clean, report = clean_dataset(source)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output_path, index=False)
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    report = preprocess_file(root / "Dataset_10000_Bolivia_Sintetico.csv",
                             root / "Dataset_10000_Bolivia_Sintetico_limpio.csv",
                             root / "reporte_calidad_datos.json")
    print(json.dumps(report["cambios"], ensure_ascii=False, indent=2))

