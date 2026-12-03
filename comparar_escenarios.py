"""Compara A y B con el mismo protocolo; no interpreta diferencias como causalidad."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from Dataset_10000_Bolivia_Sintetico_B import generate_dataset, write_dataset
from train_model import entrenar_y_guardar

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs" / "INTEGRANTE_2" / "COMPARACION_CALIDAD_DATOS.md"


def _summary(frame: pd.DataFrame) -> dict:
    rainfall = frame[["precipitacion_24h_mm", "precipitacion_3d_mm", "precipitacion_7d_mm"]]
    incoherent = ((rainfall.iloc[:, 0] > rainfall.iloc[:, 1]) |
                  (rainfall.iloc[:, 1] > rainfall.iloc[:, 2]))
    return {
        "rows": len(frame),
        "labels": {str(k): int(v) for k, v in frame["deslizamiento_ocurrido"].value_counts().sort_index().items()},
        "incoherent_rows": int(incoherent.sum()),
        "incoherent_percent": round(100 * float(incoherent.mean()), 4),
        "rain": {
            col: {"mean": float(frame[col].mean()), "median": float(frame[col].median()),
                  "p95": float(frame[col].quantile(.95)), "max": float(frame[col].max())}
            for col in rainfall.columns
        },
        "extreme_weekly_rain_rows": int((frame["precipitacion_7d_mm"] >= 500).sum()),
    }


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="georisk-ab-") as tmp:
        work = Path(tmp)
        subprocess.run([sys.executable, str(ROOT / "Dataset_10000_Bolivia_Sintetico.py")],
                       cwd=work, check=True, capture_output=True, text=True)
        frame_a = pd.read_csv(work / "Dataset_10000_Bolivia_Sintetico.csv")
        path_b = work / "Dataset_10000_Bolivia_Sintetico_B.csv"
        write_dataset(work, seed=42)
        frame_b = pd.read_csv(path_b)
        metrics, sensitivity = {}, {}
        for name, frame, path in (
            ("A", frame_a, work / "Dataset_10000_Bolivia_Sintetico.csv"),
            ("B", frame_b, path_b),
        ):
            out = work / f"artifacts_{name}"
            metrics[name] = entrenar_y_guardar(path, out, scenario=name)
            sensitivity[name] = json.loads((out / "metricas_evaluacion.json").read_text(encoding="utf-8"))["winsorization_sensitivity"]
        s_a, s_b = _summary(frame_a), _summary(frame_b)
        lines = [
            "# Comparación de calidad y modelos: escenarios A/B", "",
            "Ejecución reproducible con semilla 42, 10.000 filas por escenario, "
            "validación determinista, `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, "
            "Random Forest de hiperparámetros fijos y ajuste de preprocesamiento solo en entrenamiento.", "",
            "**Lectura:** B cambia la generación de lluvia y, por tanto, el índice y las etiquetas resultantes. "
            "Las métricas describen estos dos datos sintéticos; no aíslan causalmente el efecto de la limpieza. "
            "Cada escenario conserva su partición derivada de la misma regla, pero los grupos de predictores pueden variar.", "",
            "## Calidad y precipitación", "",
            "| Medida | A original | B coherente |", "|---|---:|---:|",
            f"| Filas | {s_a['rows']} | {s_b['rows']} |",
            f"| Etiqueta 0 / 1 | {s_a['labels'].get('0', 0)} / {s_a['labels'].get('1', 0)} | {s_b['labels'].get('0', 0)} / {s_b['labels'].get('1', 0)} |",
            f"| Filas incoherentes | {s_a['incoherent_rows']} ({s_a['incoherent_percent']}%) | {s_b['incoherent_rows']} ({s_b['incoherent_percent']}%) |",
            f"| Eventos con lluvia 7d >= 500 mm | {s_a['extreme_weekly_rain_rows']} | {s_b['extreme_weekly_rain_rows']} |",
            "", "| Variable | A media / p95 / max | B media / p95 / max |",
            "|---|---:|---:|",
        ]
        for col in s_a["rain"]:
            a, b = s_a["rain"][col], s_b["rain"][col]
            lines.append(f"| {col} | {a['mean']:.2f} / {a['p95']:.2f} / {a['max']:.2f} | {b['mean']:.2f} / {b['p95']:.2f} / {b['max']:.2f} |")
        lines += ["", "## Random Forest (estrategia predefinida sin winsorización)", "",
                  "| Métrica | A | B |", "|---|---:|---:|"]
        key_map = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"),
                   ("precision", "Precision"), ("recall", "Recall"), ("f1_binario", "F1 binario"),
                   ("f1_macro", "F1 macro"), ("roc_auc", "ROC-AUC"), ("brier_score", "Brier score"),
                   ("falsos_positivos", "Falsos positivos"), ("falsos_negativos", "Falsos negativos")]
        for key, label in key_map:
            lines.append(f"| {label} | {_fmt(metrics['A'][key])} | {_fmt(metrics['B'][key])} |")
        lines += ["", "| Matriz de confusión (TN FP / FN TP) | A | B |", "|---|---|---|"]
        lines.append(f"| Valores | {metrics['A']['matriz_confusion_tn_fp_fn_tp']} | {metrics['B']['matriz_confusion_tn_fp_fn_tp']} |")
        lines += ["", "Se ejecuta además la sensibilidad con winsorización de cuantiles 1%/99%, ajustada solo en train. "
                  "El modelo desplegado se fija a priori sin winsorización para conservar extremos plausibles; "
                  "el holdout no decide la estrategia.", "",
                  "| Escenario | Eventos lluvia 7d >=500 antes | Después de límites train 1%-99% |",
                  "|---|---:|---:|"]
        for name in ("A", "B"):
            winsorized = sensitivity[name]["con_winsorizacion_ajustada_en_train"]
            lines.append(f"| {name} | {winsorized['extreme_weekly_rain_rows_original']} | {winsorized['extreme_weekly_rain_rows_after_train_fitted_bounds']} |")
        lines += ["", "| Escenario | Lluvia 7d p95 original / winsorizada | Lluvia 7d máximo original / winsorizada |",
                  "|---|---:|---:|"]
        for name in ("A", "B"):
            impact = sensitivity[name]["con_winsorizacion_ajustada_en_train"]["precipitation_distribution_sensitivity"]["precipitacion_7d_mm"]
            lines.append(f"| {name} | {impact['original_p95']:.2f} / {impact['after_train_fitted_bounds_p95']:.2f} | {impact['original_max']:.2f} / {impact['after_train_fitted_bounds_max']:.2f} |")
        lines += ["", "## Métricas de sensibilidad por estrategia", "",
                  "| Escenario | Estrategia | Accuracy | F1 macro | F1 binario | Recall | FN | ROC-AUC |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for name in ("A", "B"):
            for strategy in ("sin_winsorizacion", "con_winsorizacion_ajustada_en_train"):
                m = sensitivity[name][strategy]["metricas"]
                lines.append(f"| {name} | {strategy} | {m['accuracy']:.4f} | {m['f1_macro']:.4f} | {m['f1_binario']:.4f} | {m['recall']:.4f} | {m['falsos_negativos']} | {m['roc_auc']:.4f} |")
        lines += ["", "Los eventos extremos continúan en los datos originales; "
                  "su reducción en la variante winsorizada es un análisis de sensibilidad.", ""]
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text("\n".join(lines), encoding="utf-8")
        print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
