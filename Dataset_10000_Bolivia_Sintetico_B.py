"""Genera escenario B con acumulaciones de lluvia anidadas y reproducibles.

El generador A se conserva sin cambios en Dataset_10000_Bolivia_Sintetico.py.
Las columnas, fórmula del índice y fórmula probabilística de la etiqueta se
mantienen; cambia únicamente la construcción de precipitación y, como
consecuencia, sus valores derivados, el índice y las etiquetas sorteadas.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_RECORDS = 10_000
GENERATOR_VERSION = "scenario-b-coherent-rain-v1"
OUTPUT = "Dataset_10000_Bolivia_Sintetico_B.csv"


def generate_dataset(n_records: int = N_RECORDS, seed: int = SEED) -> pd.DataFrame:
    seed_sequence = np.random.SeedSequence(seed)
    weather_rng, terrain_rng, category_rng, risk_rng, label_rng = [
        np.random.default_rng(child) for child in seed_sequence.spawn(5)
    ]

    # 24 h es el último día; los dos días anteriores suman a 3 días;
    # cuatro días anteriores suman a 7 días. Los incrementos nunca son negativos.
    rain_24h = weather_rng.exponential(scale=15, size=n_records)
    prior_2d = weather_rng.exponential(scale=15, size=(n_records, 2)).sum(axis=1)
    prior_4d = weather_rng.exponential(scale=30, size=(n_records, 4)).sum(axis=1)
    extreme_event = weather_rng.choice([0.0, 500.0, 800.0], size=n_records,
                                       p=[0.90, 0.08, 0.02])
    rain_3d = rain_24h + prior_2d
    rain_7d = rain_3d + prior_4d + extreme_event

    df = pd.DataFrame({
        "id_registro": np.arange(1, n_records + 1),
        "departamento": category_rng.choice(
            ["La Paz", "Cochabamba", "Chuquisaca", "Tarija", "Oruro", "Potosi"], n_records),
        "precipitacion_24h_mm": rain_24h,
        "precipitacion_3d_mm": rain_3d,
        "precipitacion_7d_mm": rain_7d,
        "pendiente_grados": terrain_rng.normal(30, 15, n_records).clip(0, 90),
        "elevacion_m": terrain_rng.uniform(500, 5000, n_records),
        "humedad_pct": terrain_rng.normal(60, 20, n_records).clip(0, 100),
        "tipo_suelo": category_rng.choice(["Franco", "Arcilloso", "Arenoso", "Limoso"], n_records),
        "geologia": category_rng.choice(["Sedimentaria", "Metamórfica", "Ígnea"], n_records),
    })

    # Fórmula conservada del escenario A; sus entradas de lluvia ahora son B.
    df["score_riesgo_bruto"] = (
        (df["precipitacion_7d_mm"] / df["precipitacion_7d_mm"].max() * 35)
        + (df["pendiente_grados"] / 90 * 25)
        + (df["humedad_pct"] / 100 * 15)
        + risk_rng.normal(0, 5, n_records)
    )
    score_min = df["score_riesgo_bruto"].min()
    score_max = df["score_riesgo_bruto"].max()
    df["indice_riesgo_deslizamiento"] = (
        (df["score_riesgo_bruto"] - score_min) / (score_max - score_min) * 100
    )
    probability = df["indice_riesgo_deslizamiento"] / 100
    df["deslizamiento_ocurrido"] = label_rng.binomial(1, probability)
    return df


def _git_commit(script_path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--follow", "--", script_path.name],
            cwd=script_path.parent, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_dataset(root: Path, n_records: int = N_RECORDS, seed: int = SEED) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    dataset_path = root / OUTPUT
    df = generate_dataset(n_records, seed)
    # newline="" evita la conversión automática a CRLF en Windows; se usa UTF-8/LF.
    with dataset_path.open("w", encoding="utf-8", newline="") as handle:
        df.to_csv(handle, index=False, lineterminator="\n")
    dataset_bytes = dataset_path.read_bytes()
    logical_dataset_bytes = dataset_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    script_path = Path(__file__).resolve()
    manifest = {
        "scenario": "B",
        "generator_version": GENERATOR_VERSION,
        "generator_file": script_path.name,
        "generator_git_commit": _git_commit(script_path),
        "generator_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
        "dataset_file": dataset_path.name,
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "dataset_logical_sha256": hashlib.sha256(logical_dataset_bytes).hexdigest(),
        "csv_encoding": "UTF-8",
        "csv_line_ending": "LF",
        "seed": seed,
        "records": int(len(df)),
        "columns": df.columns.tolist(),
        "label_distribution": {str(k): int(v) for k, v in
                                df["deslizamiento_ocurrido"].value_counts().sort_index().items()},
        "label_formula": "Binomial(1, indice_riesgo_deslizamiento / 100); mecanismo conservado de A.",
        "risk_score_formula": "precipitacion_7d/max*35 + pendiente/90*25 + humedad/100*15 + Normal(0,5); fórmula conservada de A.",
        "rainfall_formula": {
            "24h": "incremento día más reciente ~ Exponencial(escala=15 mm)",
            "3d": "24h + dos incrementos anteriores ~ Exponencial(escala=15 mm)",
            "7d": "3d + cuatro incrementos anteriores ~ Exponencial(escala=30 mm) + evento [0,500,800] con probabilidades [0.90,0.08,0.02]",
        },
        "rainfall_incoherent_rows": int(((df["precipitacion_24h_mm"] > df["precipitacion_3d_mm"])
                                           | (df["precipitacion_3d_mm"] > df["precipitacion_7d_mm"])).sum()),
        "precipitation_summary": {
            col: {"mean": float(df[col].mean()), "median": float(df[col].median()),
                  "p95": float(df[col].quantile(0.95)), "max": float(df[col].max()),
                  "extreme_7d_ge_500_count": int((df[col] >= 500).sum()) if col == "precipitacion_7d_mm" else None}
            for col in ["precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm"]
        },
        "scenario_a_preserved": "Dataset_10000_Bolivia_Sintetico.py; B does not overwrite A.",
    }
    manifest_path = root / "manifest_scenario_b.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    result = write_dataset(project_root)
    print(json.dumps({key: result[key] for key in (
        "scenario", "generator_version", "dataset_sha256", "seed", "records",
        "label_distribution", "rainfall_incoherent_rows", "precipitation_summary",
    )}, ensure_ascii=False, indent=2))
