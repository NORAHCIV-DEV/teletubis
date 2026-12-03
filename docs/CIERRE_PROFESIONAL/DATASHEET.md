# Datasheet — escenarios A y B

Datos sintéticos generados por scripts reproducibles; no corresponden a personas ni a eventos de campo. Semilla 42. 10.000 filas y 13 columnas en cada escenario. A: 5.618 negativos, 4.382 positivos, 4.755 incoherencias entre acumulados. B: 5.772 negativos, 4.228 positivos, cero incoherencias. Valores reportados y verificados en evidencias del equipo; regenerar y comprobar el manifiesto.

| Variable | Tipo/unidad | Uso |
|---|---|---|
| id_registro | entero | identidad, excluido del modelo |
| departamento | categoría | predictor |
| precipitacion_24h_mm | mm | predictor |
| precipitacion_3d_mm | mm | predictor |
| precipitacion_7d_mm | mm | predictor |
| pendiente_grados | grados | predictor |
| elevacion_m | m | predictor |
| humedad_pct | % | predictor |
| tipo_suelo | categoría | predictor |
| geologia | categoría | predictor |
| score_riesgo_bruto | continuo | generador, excluido |
| indice_riesgo_deslizamiento | 0–100 | generador, excluido |
| deslizamiento_ocurrido | 0/1 | objetivo, excluido de X |

B genera incrementos no negativos y conserva los extremos plausibles. A y B no son observaciones pareadas. La firma física de B con LF es b85a0233be42d9c3ffd5b67a531f6152b5c003973863685e5a06beee076dcc46. La firma histórica CRLF es 7cd2529e65571a0b6138639fe2f9bdf3a4101ee3353eb2a177e06d7fa8e28cc7. Otros protocolos pueden utilizar firmas lógicas distintas.

No usar para inferencias sobre la incidencia real en departamentos de Bolivia. La etiqueta es simulada mediante distribución binomial condicionada al índice sintético.
