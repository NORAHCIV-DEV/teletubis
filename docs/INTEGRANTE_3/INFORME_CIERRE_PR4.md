# Informe de cierre del Integrante 3 — PR #4

**Proyecto:** GeoRisk AI  
**Repositorio:** [NORAHCIV-DEV/teletubis](https://github.com/NORAHCIV-DEV/teletubis)  
**Rama:** `feat/analisis-sensibilidad` → `develop`  
**PR:** [#4 — Análisis de sensibilidad](https://github.com/NORAHCIV-DEV/teletubis/pull/4)  
**SHA remoto comprobado:** `5dc15c70ba0061544ee019ad4f5a736624dc0e6f`  
**Fecha:** 3 de diciembre de 2026

## Resultado

Se integraron en la rama del PR los cambios actuales de `develop` (incluidos los PR #5 y #6), se conservaron los commits previos del Integrante 3 y se publicó la actualización en el PR #4 abierto. La rama remota coincide con el SHA indicado y GitHub la marca como integrable (`mergeable`). No se modificaron directamente `main` ni `develop`, no se hizo force push y no se fusionó ningún PR.

## Entregables y verificaciones

| Punto | Resultado comprobado |
|---|---|
| Escenario A | EDA y evaluación conservados; el EDA mantiene las filas aunque algunas sean físicamente incoherentes. |
| Escenario B | Comparación y métricas del notebook conservadas; datasets A y B son independientes, no pareados. |
| Comparación EDA A/B | Distribuciones, coherencia, correlaciones y tasas departamentales documentadas. |
| Métricas | Árbol y Regresión Logística reportados por separado para A y B con el mismo protocolo académico. |
| Sensibilidad física | A: 2.000 observaciones evaluadas; 954 originales incoherentes excluidas del análisis restringido y 1.046 válidas por variable (humedad: 1.013 válidas y 33 sin cambio). B: 2.000 evaluadas; 2.000 válidas por variable (humedad: 1.962 válidas y 38 sin cambio). El notebook separa propuestas, recortes, cambios efectivos, rechazos y cambio medio solo sobre perturbaciones válidas. |
| Notebook | `notebooks/Analisis_Sensibilidad_GeoRisk_AI.ipynb` ejecutado completamente con nbconvert: 12 celdas de código y cero excepciones. |
| Dependencias | Python 3.11.5; NumPy 1.26.2, pandas 2.1.4, scikit-learn 1.3.2, matplotlib 3.8.2, seaborn 0.13.0, pytest 9.2.0 y httpx 0.25.2 en el entorno verificado. `pip check`: no se encontraron requisitos rotos. |
| Pruebas | `pytest -q`: 47 aprobadas, 0 fallidas; 14 avisos de dependencias/de detección de CPU. |
| Generador y hashes | Se conservaron los hashes/manifiestos académicos. La firma lógica del snapshot B es `e5d8d7db…6d71`; el snapshot incluido corresponde al manifiesto académico. El generador actual de `develop` es posterior, pero al regenerar con semilla 42 produce los mismos datos (10.000 filas; 0 incoherencias de lluvia). No se modificó el generador del Integrante 2. |
| Archivos generados | `Dataset_10000_Bolivia_Sintetico_B.csv` está excluido por `.gitignore`; los manifiestos permanecen versionados. `.gitignore` coincide con `develop`. |
| README | PR #4 dejó de modificar `README.md` para evitar solapar el PR #8, que incorpora el rol “Colaborador” de `@JADDE2005`. |
| Integración de protocolos | La documentación distingue la comparación académica Árbol/Logística (holdout estratificado 80/20 y `StratifiedKFold`) del Random Forest del sistema (`StratifiedGroupKFold`). El holdout académico no se usó para ajustar hiperparámetros ni elegir otro modelo. |
| Git | `git diff --check` limpio; README y `.gitignore` sin diferencias frente a `develop`; rama local y remota sincronizadas. |
| GitHub Actions | Sobre el SHA remoto actual: `pruebas-python` aprobado y `build-frontend` aprobado. |
| SonarCloud | `SonarCloud Code Analysis` aprobado sobre el SHA remoto actual; el check está verde. |
| Quality Gate | El check de SonarCloud finalizó con éxito. |

## Commits de la actualización

- `364d890` — integrar `develop` actualizado.
- `e837071` — coordinar README con PR #8 y documentar los protocolos.
- `5dc15c7` — guardar la ejecución del notebook y alinear `.gitignore` con `develop`.

Los commits previos de corrección de sensibilidad y pruebas se conservaron en la rama. El PR #4 permanece abierto para decisión del administrador.

## Revisiones cruzadas

- **PR #7:** revisión enviada como **Request changes** con cuatro observaciones accionables: falta la comparación con B; `get_dummies` se ajusta antes de los splits; los contrastes usan p-valores sin ajuste por comparaciones múltiples; y la documentación/preparación K-Means no describe fielmente el servicio ni aclara el escalado fijo de las submuestras.
- **PR #8:** revisión **Approved**. Confirmé el rol de `@JADDE2005`, los tres checks verdes y que README ya no se solapa con el PR #4.

## Límites y pendientes

Los escenarios son sintéticos y las métricas A/B son descriptivas, no evidencia causal ni validación operativa. El PR #7 requiere resolver las observaciones de su revisión antes de aprobarse. El administrador debe revisar y, si corresponde, integrar el PR #4; este informe no afirma que el PR haya sido fusionado.
