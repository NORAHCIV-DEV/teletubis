"""Prueba de humo contra servidor HTTP real y frontend compilado (sin navegador)."""
import json
import urllib.request
import urllib.error


def get(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main():
    base = "http://127.0.0.1:8000"
    assert get(base + "/health")["status"] == "ready"
    info = get(base + "/info")
    result = get(base + "/resultados")
    assert result["verificado"] is True
    assert result["origen"]["artifact_set_id"] == info["artifact_set_id"]
    assert result["origen"]["partition_id"] == info["partition_id"]
    assert round(result["metricas"]["accuracy"], 4) == info["accuracy"]
    assert round(result["metricas"]["f1_macro"], 4) == info["f1_macro"]
    assert get(base + "/segmentacion")["scenario"] == info["scenario"]
    payload = {"precipitacion_24h_mm": 10, "precipitacion_3d_mm": 35,
               "precipitacion_7d_mm": 100, "pendiente_grados": 30, "elevacion_m": 2500,
               "humedad_pct": 60, "departamento": "La Paz", "tipo_suelo": "Arcilloso",
               "geologia": "Sedimentaria"}
    assert 0 <= get(base + "/predecir", payload)["probabilidad"] <= 1
    try:
        get(base + "/predecir", dict(payload, precipitacion_24h_mm=90))
    except urllib.error.HTTPError as exc:
        assert exc.code == 422
    else:
        raise AssertionError("Se aceptaron lluvias incoherentes")
    with urllib.request.urlopen("http://127.0.0.1:5173/", timeout=15) as response:
        assert response.status == 200
        assert b'root' in response.read()
    print("HTTP real: health, info, resultados, segmentacion, predicción y frontend estático OK")


if __name__ == "__main__":
    main()
