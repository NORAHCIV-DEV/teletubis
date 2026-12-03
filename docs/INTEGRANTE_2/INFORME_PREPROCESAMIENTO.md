# Informe de Integrante 2: preprocesamiento

## Alcance

Correcciones realizadas exclusivamente en la rama `fix/preprocesamiento-datos`, que alimenta el PR #5 hacia `develop`. El generador original A se conserva; los cambios de compatibilidad en FastAPI son necesarios para que la inferencia reutilice el mismo transformador serializado. El PR sigue abierto y no se ha fusionado.

## Hallazgos corregidos

- Separé la validación determinista de las transformaciones que aprenden parámetros. Medianas, modas, codificación, límites opcionales y escalado se ajustan desde `X_train`; holdout se transforma con `transform`.
- La partición es `StratifiedGroupKFold` con semilla 42 y agrupa observaciones con predictores idénticos para evitar que equivalentes queden a ambos lados. SMOTE se ejecuta solo con datos transformados de entrenamiento.
- Las etiquetas aceptadas son exactamente 0 y 1. Nulos, no numéricos, infinitos, fracciones y valores fuera de rango se excluyen y cuentan. No se imputan etiquetas.
- Los duplicados exactos, IDs inválidos, IDs repetidos y etiquetas contradictorias por ID se contabilizan. Las filas con IDs repetidos diferentes se excluyen en conjunto; no se elige una fila arbitraria.
- Normalicé acentos, mayúsculas/minúsculas, espacios y alias de categorías. Categorías desconocidas pasan a faltante durante validación y se imputan usando solo train; una categoría desconocida en una solicitud API devuelve 422.
- Por defecto no se winsorizan predictores. Se conserva una variante de sensibilidad con límites 1%-99% aprendidos solo desde train; no se usa el holdout para escoger la estrategia.
- FastAPI carga el preprocesador serializado, respeta el orden de predictores y no reajusta por solicitud. `/info` consume el archivo de métricas de esa misma ejecución.
- K-Means transforma seis predictores numéricos sin exigir la etiqueta. Se mantienen sus artefactos, perfiles y `/segmentacion`.

## Calidad observada

| Indicador | A original | B corregido |
|---|---:|---:|
| Filas originales / finales | 10.000 / 10.000 | 10.000 / 10.000 |
| Filas eliminadas por los controles | 0 | 0 |
| Nulos originales | 0 | 0 |
| Duplicados exactos / IDs repetidos | 0 / 0 | 0 / 0 |
| Etiquetas inválidas | 0 | 0 |
| Lluvia incoherente | 4.755 (47,55%) | 0 (0%) |
| Valores IQR detectados / filas afectadas | 2.279 / 2.121 | 1.929 / 1.726 |
| Lluvia 7d ≥500 mm preservada | 1.204 | 1.008 |

Los conteos IQR identifican valores estadísticos atípicos; no implican que sean errores ni que se hayan eliminado. Se reportan por separado valores y filas afectadas.

## Fuga de información

La prueba ajusta el transformador solo con `X_train`, conserva medianas, límites y medias del scaler, cambia valores de evaluación a extremos y ejecuta `transform`. Los parámetros aprendidos permanecen idénticos. El entrenamiento también verifica que el solapamiento de grupos equivalentes entre train y evaluación sea cero.

## Referencias y límites

- La comparación de A y B se encuentra en [COMPARACION_CALIDAD_DATOS.md](COMPARACION_CALIDAD_DATOS.md).
- La receta y el hash reproducible están en [ESCENARIO_B_DATASET_CORREGIDO.md](ESCENARIO_B_DATASET_CORREGIDO.md) y [MANIFIESTO_ESCENARIO_B.json](MANIFIESTO_ESCENARIO_B.json).
- Resultados de ejecución y limitaciones: [RESULTADOS_PRUEBAS.md](RESULTADOS_PRUEBAS.md).
- Contrato de transformaciones e inferencia: [CONTRATO_PREPROCESAMIENTO.md](CONTRATO_PREPROCESAMIENTO.md).

La diferencia de métricas entre A y B no es una estimación causal del efecto de limpiar datos: el mecanismo de lluvia cambia entradas al índice y, por ello, las etiquetas simuladas también cambian. `GET /resultados` no existe en esta rama y no se declara implementado ni probado. El build del frontend requiere Node/npm, que no está instalado en el entorno local usado para esta revisión.
