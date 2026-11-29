# Escenario B reproducible

## Generación

En la raíz del repositorio ejecuta:

```powershell
python Dataset_10000_Bolivia_Sintetico_B.py
python preprocesamiento_datos.py
python train_model.py
python train_kmeans.py
```

El primer comando crea localmente `Dataset_10000_Bolivia_Sintetico_B.csv` y `manifest_scenario_b.json`. Los CSV se ignoran en Git para no subir datos generados; este documento conserva el manifiesto revisado y sus hashes. El escenario A sigue reproducible mediante `python Dataset_10000_Bolivia_Sintetico.py`; su código no se ha alterado.

## Cambios del generador

Con semilla 42 y flujos aleatorios independientes para clima, terreno, categorías, ruido de riesgo y etiqueta:

- Lluvia 24 h: incremento diario ~ exponencial con escala 15 mm.
- Lluvia 3 días: incremento 24 h + dos incrementos diarios anteriores, cada uno con escala 15 mm.
- Lluvia 7 días: total 3 días + cuatro incrementos anteriores con escala 30 mm + evento de 0, 500 u 800 mm con probabilidades 0,90, 0,08 y 0,02.
- Por construcción, los incrementos son no negativos y `24h <= 3d <= 7d`.
- Se mantienen el cálculo del índice y la fórmula de etiqueta de A: `Binomial(1, indice_riesgo_deslizamiento / 100)`. Cambia el clima de entrada, así que cambian el índice calculado y las etiquetas observadas aunque la fórmula sea la misma.

## Datos reproducidos

- 10.000 filas y semilla 42.
- Etiqueta 0: 5.772; etiqueta 1: 4.228.
- Hash SHA-256 del CSV: `7cd2529e65571a0b6138639fe2f9bdf3a4101ee3353eb2a177e06d7fa8e28cc7`.
- Hash SHA-256 del generador: `3a6f2e1e9e92b14144512fd27341faa22837dd871a2b53246bee20805cc4e6d5`.
- Commit que contiene el generador: `e78ca995d4e1bfdbc1aac149a291eb2aa198a632`.
- Filas incoherentes: 0 de 10.000.
- Eventos con lluvia semanal ≥500 mm: 1.008.

Las medias / p95 / máximos de lluvia 24 h son 15,06 / 45,88 / 138,37 mm; 3 días 45,06 / 94,31 / 209,89 mm; 7 días 221,50 / 675,86 / 1.232,93 mm.

El diccionario de columnas y manifiesto completo está en [MANIFIESTO_ESCENARIO_B.json](MANIFIESTO_ESCENARIO_B.json). Las diferencias de distribución respecto de A y el impacto de la sensibilidad de winsorización están en [COMPARACION_CALIDAD_DATOS.md](COMPARACION_CALIDAD_DATOS.md).
