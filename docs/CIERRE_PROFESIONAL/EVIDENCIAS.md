# Evidencias profesionales

El experimento complementario `python -m experiments.rf_frozen_ab` requiere regenerar A y B previamente. Conserva la configuración congelada disponible en los informes del administrador (100 árboles, profundidad 5, split 20, hoja 10, max_features .5, balanced_subsample, seed 42). Usa preprocesamiento actual dentro del ajuste y una partición declarada de 6.000/2.000/2.000. No es recuperación exacta del pipeline original ni de sus cuatro commits locales. No reemplaza el clasificador servido. Los resultados históricos quedan separados y no se ajustan umbrales con el conjunto de auditoría.

La CI guarda métricas, predicciones, calibración, importancia por permutación e IDs. No se declaran nuevas métricas hasta ejecutar y revisar estos artefactos. La importancia por permutación no equivale a SHAP ni a causalidad.

La CI de demostración construye Docker, hace solicitudes HTTP y utiliza Chromium para navegar por dashboard, resultados, segmentación y configuración. Las capturas se guardan en el artefacto browser-evidence. No se considera una captura como validación exhaustiva de todas las pantallas o dispositivos.

Pendientes: recuperar implementación local original; SHAP con validación de aditividad; simulador adicional, filtros/exportaciones y dashboard de comparación de modelos; revisión externa, protección de ramas, docente, pruebas conjuntas y release.
