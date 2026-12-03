# Análisis exploratorio de datos (EDA)

## Comparación descriptiva de escenarios A y B

Escenario A se generó con `Dataset_10000_Bolivia_Sintetico.py` (SHA-256 del CSV: `a449212f29de5e4366d634e72da23793bcbb631cee2bf177641473186124d0f2`); B se ejecutó desde el snapshot aislado del commit `e78ca995d4e1bfdbc1aac149a291eb2aa198a632` del generador B del Integrante 2 (SHA-256 del generador: `3a6f2e1e9e92b14144512fd27341faa22837dd871a2b53246bee20805cc4e6d5`). No se fusionó esa rama ni se modificó su generador. Ambos tienen 10.000 filas, las mismas 13 columnas, cero nulos y cero duplicados.

| Medida | A | B |
|---|---:|---:|
| Etiqueta 0 / 1 | 5.618 / 4.382 | 5.772 / 4.228 |
| Filas con incoherencia 24h > 3d o 3d > 7d | 4.755 | 0 |
| Precipitación 24h: media / mediana / máximo (mm) | 14,99 / 10,45 / 137,09 | 15,06 / 10,37 / 138,37 |
| Precipitación 3d: media / mediana / máximo (mm) | 44,95 / 31,01 / 410,61 | 45,06 / 40,30 / 209,89 |
| Precipitación 7d: media / mediana / máximo (mm) | 179,73 / 98,12 / 2.066,28 | 221,50 / 166,22 / 1.232,93 |

En B, la lluvia 7d media fue 197,01 mm para clase 0 y 254,94 mm para clase 1; pendiente media 28,69° y 32,07°; humedad media 58,10 % y 62,34 %, respectivamente. En A, las medias correspondientes de clase 0/1 fueron lluvia 7d 155,43/210,88 mm, pendiente 28,73/32,45° y humedad 58,28/61,39 %.

En A hubo 2.532 filas con 24h > 3d y 2.449 con 3d > 7d; pueden solaparse. En B se cumple `precipitacion_24h_mm <= precipitacion_3d_mm <= precipitacion_7d_mm` en todas las filas. Aunque ambos mantienen el esquema y las fórmulas de puntuación y etiqueta, cambia la construcción de lluvia y el generador usa secuencias aleatorias independientes; por ello las observaciones y etiquetas no están emparejadas. B modifica la distribución y la tasa de clase, así que diferencias de métricas entre escenarios no demostrarían por sí mismas una mejora causal.

Las correlaciones descriptivas con la etiqueta también cambian entre A y B: lluvia 7d 0,1277 / 0,1554; pendiente 0,1245 / 0,1143; humedad 0,0791 / 0,1080. La tasa sintética por departamento varió de 43,51 % a 44,92 % en A y de 41,65 % a 43,18 % en B. Estas tasas describen el simulador, no territorios reales. El notebook incluye histogramas de lluvia, matrices de correlación y tasas por departamento con escalas comparables. Para B se conserva el hash original de bytes del manifiesto del Integrante 2 (`7cd2529e65571a0b6138639fe2f9bdf3a4101ee3353eb2a177e06d7fa8e28cc7`); el CSV canónico con saltos LF produce `b85a0233be42d9c3ffd5b67a531f6152b5c003973863685e5a06beee076dcc46` y la firma lógica de sus valores es `e5d8d7dbf7a83d7535b28c17e2e44cd39e5448907ccd9ae7de91003a4e676d71`. Estos hashes permiten distinguir la serialización original de una firma reproducible independiente de saltos de línea.

El EDA se ejecutó sobre los 10.000 registros antes de ajustar modelos. Las distribuciones de lluvia presentan asimetría y colas derechas; precipitación 7d tiene media 179,73 mm, mediana 98,12 mm y máximo 2.066,28 mm. Pendiente promedia 30,36° (mediana 30,17°), humedad 59,64 % (mediana 59,50 %) y elevación 2.761,38 m (mediana 2.744,14 m).

## Diferencias descriptivas por clase

| Variable | Clase 0: media | Clase 0: mediana | Clase 1: media | Clase 1: mediana |
|---|---:|---:|---:|---:|
| Precipitación 24 h (mm) | 14,98 | 10,39 | 15,00 | 10,47 |
| Precipitación 3 días (mm) | 45,15 | 31,56 | 44,70 | 30,27 |
| Precipitación 7 días (mm) | 155,43 | 88,58 | 210,88 | 114,94 |
| Pendiente (°) | 28,73 | 28,71 | 32,45 | 32,06 |
| Elevación (m) | 2.750,35 | 2.726,58 | 2.775,53 | 2.769,89 |
| Humedad (%) | 58,28 | 58,39 | 61,39 | 61,04 |

En esta muestra la clase 1 presenta mayores medias de lluvia de 7 días, pendiente y humedad. Las distribuciones se solapan y estas diferencias son descriptivas; no establecen causalidad.

## Correlación y categorías

La correlación lineal con el objetivo es 0,128 para precipitación 7d, 0,124 para pendiente y 0,079 para humedad. Precipitación 24h (0,001), precipitación 3d (-0,005) y elevación (0,010) presentan correlaciones cercanas a cero. Score e índice correlacionan 0,240 cada uno; están incluidos en el mapa solo como explicación exploratoria y no participan en el entrenamiento.

Las tasas del objetivo por categoría variaron entre 43,51 % y 44,92 % en departamentos; entre 42,98 % y 45,40 % en tipos de suelo; y entre 43,42 % y 44,41 % en geologías. La categoría Arcilloso presentó 45,40 %, y la categoría Arenoso 42,98 %. Diferencias pequeñas dentro de datos simulados no deben convertirse en afirmaciones territoriales.

## Visualizaciones guardadas

El notebook contiene histogramas por clase, boxplots, tasas de clase por categoría y una matriz de correlación. Las escalas simétrico-logarítmicas en acumulados de lluvia ayudan a visualizar la asimetría y los valores extremos.
