# Model Card — Random Forest de GeoRisk AI

## Finalidad y alcance
Clasificador binario experimental sobre datos sintéticos. No validado para emisión de alertas, evacuaciones, vigilancia real ni decisiones de seguridad. Las bandas 25/50/75 son categorías de presentación, no probabilidades calibradas de daño real.

## Configuración
Random Forest de 100 árboles, Gini, profundidad máxima 5, min_samples_split 10, class_weight balanced, semilla 42. El contrato integrado aprende imputación, codificación y escalado en entrenamiento; SMOTE se aplica en entrenamiento. Posible interpolación fraccionaria de dummies. La winsorización se mantiene desactivada.

## Datos y evaluación
Nueve predictores; ID, score e índice excluidos. A conserva el histórico con incoherencias; B contiene lluvia acumulada coherente. Escenarios independientes. El bundle servido usa StratifiedGroupKFold; las comparaciones académicas pueden usar otra partición. No combinar cifras de diferentes protocolos.

## Métricas y procedencia
Consultar GET /info y GET /resultados y los manifiestos generados en la ejecución concreta. El indicador prioritario de diagnóstico es F1 macro junto con recall positivo, FN, FP, ROC-AUC y calibración. No hay un coste operativo validado de falsos negativos. No se declara superioridad ni se reemplaza el modelo por un candidato experimental.

## Riesgos y límites
Etiquetas sorteadas a partir de una función sintética; sin eventos de campo, validación espacial/temporal, calibración externa, ni cobertura territorial representativa. Importancia por permutación y SHAP describen comportamiento del modelo, no causas físicas. Requiere validación externa y revisión especializada antes de cualquier uso operacional.

## Versionamiento
Registrar SHA de código, dataset, orden de predictores, partición, métricas y artefactos. API version y release Git son identificadores diferentes. No se certifica una release hasta cumplir los criterios de aceptación.
