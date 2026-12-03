import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from scenario_ab import (  # noqa: E402
    _ids_sha256,
    _logical_sha256,
    _sha256,
    _test_metrics,
    physical_coherence_mask,
    sensitivity_for_model,
)


class SimpleProbabilityModel:
    def predict_proba(self, frame):
        p = 0.1 + frame["pendiente_grados"].to_numpy() / 1000
        return np.column_stack([1 - p, p])

    def predict(self, frame):
        return (self.predict_proba(frame)[:, 1] >= 0.15).astype(int)


def physical_frame(**changes):
    size = max((len(value) for value in changes.values()), default=1)
    frame = pd.DataFrame({
        "precipitacion_24h_mm": [2.0] * size,
        "precipitacion_3d_mm": [4.0] * size,
        "precipitacion_7d_mm": [8.0] * size,
        "pendiente_grados": [30.0] * size,
        "humedad_pct": [50.0] * size,
    })
    for name, values in changes.items():
        frame[name] = values
    return frame


def test_physical_validation_enforces_rainfall_slope_and_humidity_bounds():
    good = physical_frame()
    assert physical_coherence_mask(good).tolist() == [True]
    for changes in (
        {"precipitacion_24h_mm": [-1.0]},
        {"precipitacion_24h_mm": [5.0]},
        {"precipitacion_3d_mm": [9.0]},
        {"pendiente_grados": [90.1]},
        {"humedad_pct": [100.1]},
    ):
        assert physical_coherence_mask(physical_frame(**changes)).tolist() == [False]


def test_originally_incoherent_rows_are_counted_and_rejected():
    test = pd.concat([
        physical_frame(),
        physical_frame(precipitacion_24h_mm=[5.0]),
    ], ignore_index=True)
    train = pd.concat([physical_frame(), physical_frame()], ignore_index=True)
    report = sensitivity_for_model(
        SimpleProbabilityModel(), train, test, ["precipitacion_24h_mm"]
    ).iloc[0]
    assert report.observaciones_evaluadas == 2
    assert report.observaciones_originalmente_incoherentes == 1
    assert report.perturbaciones_rechazadas == 1
    assert report.perturbaciones_validas + report.perturbaciones_sin_cambio + report.perturbaciones_rechazadas == 2


def test_rainfall_perturbation_is_clipped_to_accumulated_upper_bound():
    test = physical_frame(precipitacion_24h_mm=[4.0], precipitacion_3d_mm=[4.5])
    train = pd.DataFrame({"precipitacion_24h_mm": [0.0, 2.0]})
    report = sensitivity_for_model(
        SimpleProbabilityModel(), train, test, ["precipitacion_24h_mm"]
    ).iloc[0]
    assert report.perturbaciones_recortadas == 1
    assert report.perturbaciones_validas == 1
    assert report.perturbaciones_rechazadas == 0


def test_slope_and_humidity_perturbations_are_clipped_at_maximum():
    test = physical_frame(pendiente_grados=[80.0], humedad_pct=[90.0])
    train = pd.DataFrame({"pendiente_grados": [0.0, 30.0], "humedad_pct": [0.0, 30.0]})
    report = sensitivity_for_model(
        SimpleProbabilityModel(), train, test, ["pendiente_grados", "humedad_pct"]
    ).set_index("variable")
    assert report.loc["pendiente_grados", "perturbaciones_recortadas"] == 1
    assert report.loc["pendiente_grados", "perturbaciones_validas"] == 1
    assert report.loc["humedad_pct", "perturbaciones_recortadas"] == 1
    assert report.loc["humedad_pct", "perturbaciones_validas"] == 1


def test_unchanged_perturbations_are_not_called_valid():
    test = physical_frame()
    train = pd.DataFrame({"precipitacion_24h_mm": [2.0, 2.0]})
    report = sensitivity_for_model(
        SimpleProbabilityModel(), train, test, ["precipitacion_24h_mm"]
    ).iloc[0]
    assert report.perturbaciones_sin_cambio == 1
    assert report.perturbaciones_validas == 0
    assert np.isnan(report.cambio_medio_probabilidad_validas)


def test_sensitivity_delta_is_averaged_only_on_valid_observations():
    test = pd.concat([
        physical_frame(pendiente_grados=[89.0]),
        physical_frame(pendiente_grados=[95.0]),
    ], ignore_index=True)
    train = pd.DataFrame({"pendiente_grados": [0.0, 20.0]})
    report = sensitivity_for_model(
        SimpleProbabilityModel(), train, test, ["pendiente_grados"]
    ).iloc[0]
    assert report.perturbaciones_validas == 1
    assert report.perturbaciones_rechazadas == 1
    assert np.isclose(report.cambio_medio_probabilidad_validas, 0.001)


def test_hashes_and_metrics_are_computed_deterministically(tmp_path):
    file = tmp_path / "payload.txt"
    file.write_bytes(b"abc")
    assert _sha256(file) == hashlib.sha256(b"abc").hexdigest()
    ids = pd.Series([10, 20, 30])
    assert _ids_sha256(ids) == hashlib.sha256(b"10,20,30").hexdigest()
    logical = pd.DataFrame({"x": [1.25, 2.5], "name": ["uno", "dos"]})
    lf_path, crlf_path = tmp_path / "lf.csv", tmp_path / "crlf.csv"
    lf_path.write_bytes(logical.to_csv(index=False, lineterminator="\n").encode())
    crlf_path.write_bytes(logical.to_csv(index=False, lineterminator="\r\n").encode())
    assert _sha256(lf_path) != _sha256(crlf_path)
    assert _logical_sha256(pd.read_csv(lf_path)) == _logical_sha256(pd.read_csv(crlf_path))
    model = SimpleProbabilityModel()
    frame = physical_frame(pendiente_grados=[10.0, 80.0])
    metrics = _test_metrics(model, frame, pd.Series([0, 1]), "A")
    assert metrics["TN"] == 1 and metrics["TP"] == 1
    assert metrics["FP"] == 0 and metrics["FN"] == 0
    assert 0 <= metrics["ROC-AUC"] <= 1
