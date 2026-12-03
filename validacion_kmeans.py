"""Validación técnica de la segmentación K-Means de GeoRisk AI.

Responsable: Integrante 4 (rama feat/comparacion-algoritmos).

K-Means no se puede comparar con los clasificadores (no usa la variable objetivo, así que no
tiene exactitud, recall ni F1). Por eso se valida aparte, con métricas propias de agrupamiento:

  1. Comparación de K = 2 a 8 con cuatro métricas: inercia (WCSS), Silhouette,
     Davies-Bouldin y Calinski-Harabasz.
  2. Estabilidad frente a la semilla: se entrena con 10 semillas distintas y se compara cada
     resultado con el de la semilla 42 mediante el índice de Rand ajustado (ARI).
  3. Estabilidad frente a los datos: se entrena con 20 submuestras del 80 % y se compara cómo
     asigna los 10.000 registros frente al modelo con todos los datos (ARI).
  4. Perfiles con K = 4 y su relación con la ocurrencia de deslizamientos, con una prueba
     chi-cuadrado (solo para interpretar: la ocurrencia NO se usa para formar los grupos).

Importante:
  - Usa el contrato ACTUAL del sistema (`kmeans_service._prepare`, desde el PR #5): seis variables,
    valores fuera de rango -> mediana, SIN recorte de percentiles (se conservan los extremos
    plausibles) y estandarización. No modifica train_kmeans.py, kmeans_service.py ni la API.
  - Se evalúan por separado los escenarios A y B (simulaciones distintas, no pareadas).
  - Estabilidad frente a semillas: transformación FIJA (mismo escalado para todas las semillas),
    así solo cambia la inicialización de K-Means.
  - Estabilidad frente a submuestras: el escalado SE REAJUSTA dentro de cada submuestra (escalado +
    K-Means como un solo pipeline), y luego se asignan los 10.000 registros.
  - La ocurrencia de deslizamiento NO participa en el ajuste; solo se usa después para describir.

Uso (desde la carpeta del proyecto):
    python validacion_kmeans.py                # A y B -> resultados_evaluacion/escenario_A|B/kmeans_*
    python validacion_kmeans.py --scenario B   # solo B -> resultados_evaluacion/actual/B/
"""
import argparse
import runpy
import sys
from pathlib import Path

import matplotlib
if "matplotlib.pyplot" not in sys.modules:   # en un notebook no se cambia el motor gráfico
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kmeans_service import FEATURES, _names, _prepare
from preprocesamiento_datos import verify_scenario_dataset

SEMILLA = 42
SALIDA = "resultados_evaluacion"
ESCENARIOS = {"A": ("Dataset_10000_Bolivia_Sintetico.csv", "Dataset_10000_Bolivia_Sintetico.py"),
              "B": ("Dataset_10000_Bolivia_Sintetico_B.csv", "Dataset_10000_Bolivia_Sintetico_B.py")}
K_SISTEMA = 4                      # el K que usa train_kmeans.py
K_RANGO = range(2, 9)
MUESTRA_SILHOUETTE = 4000          # Silhouette sobre 4.000 puntos fijos (el cálculo completo es lento)


def cargar(escenario="A"):
    """Devuelve el dataset original, los datos preparados (sin escalar) y los estandarizados."""
    archivo, generador = ESCENARIOS[escenario]
    ruta = Path(archivo)
    if not ruta.exists():
        runpy.run_path(generador, run_name="__main__")
    verify_scenario_dataset(ruta, escenario)
    crudo = pd.read_csv(ruta)
    limpio = _prepare(crudo)
    escalado = StandardScaler().fit_transform(limpio)
    return crudo, limpio, escalado


def entrenar(X, k, semilla=SEMILLA):
    """Misma configuración que kmeans_service.train: n_init=10."""
    return KMeans(n_clusters=k, random_state=semilla, n_init=10).fit(X)


def metricas_por_k(X, ks=K_RANGO):
    filas = []
    for k in ks:
        modelo = entrenar(X, k)
        et = modelo.labels_
        filas.append({
            "k": k,
            "inercia_wcss": round(float(modelo.inertia_), 2),
            "silhouette": round(float(silhouette_score(
                X, et, sample_size=min(MUESTRA_SILHOUETTE, len(X)), random_state=SEMILLA)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X, et)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X, et)), 1),
            "tamano_grupo_menor_pct": round(100 * np.bincount(et).min() / len(et), 1),
        })
    return pd.DataFrame(filas)


def estabilidad_semillas(X, k=K_SISTEMA, semillas=range(10)):
    """ARI de cada semilla contra la semilla 42 (1 = misma partición, 0 = como al azar)."""
    base = entrenar(X, k).labels_
    filas = []
    for s in semillas:
        m = entrenar(X, k, semilla=s)
        filas.append({"k": k, "semilla": s,
                      "ari_vs_semilla_42": round(float(adjusted_rand_score(base, m.labels_)), 4),
                      "inercia_wcss": round(float(m.inertia_), 2)})
    return pd.DataFrame(filas)


def estabilidad_submuestras(datos, ks=range(2, 7), repeticiones=20, fraccion=0.8):
    """Reajusta escalado + K-Means con el 80 % de los registros y asigna el 100 %.

    `datos`: variables preparadas SIN escalar. Se compara con el modelo de todos los datos (ARI)."""
    datos = np.asarray(datos, dtype=float)
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for k in ks:
        completo = make_pipeline(StandardScaler(), KMeans(n_clusters=k, random_state=SEMILLA,
                                                          n_init=10)).fit(datos).predict(datos)
        for r in range(repeticiones):
            idx = rng.choice(len(datos), size=int(fraccion * len(datos)), replace=False)
            parcial = make_pipeline(StandardScaler(), KMeans(n_clusters=k, random_state=SEMILLA,
                                                             n_init=10)).fit(datos[idx]).predict(datos)
            filas.append({"k": k, "repeticion": r,
                          "ari_vs_modelo_completo": round(float(adjusted_rand_score(completo, parcial)), 4)})
    return pd.DataFrame(filas)


def perfiles(crudo, limpio, X, k=K_SISTEMA):
    """Promedios por grupo, nombre del sistema y tasa de deslizamiento (solo interpretación)."""
    modelo = entrenar(X, k)
    datos = crudo.loc[limpio.index, FEATURES + ["deslizamiento_ocurrido"]].copy()
    datos["cluster"] = modelo.labels_
    tabla = datos.groupby("cluster").mean(numeric_only=True)
    tabla["cantidad"] = datos.groupby("cluster").size()
    registros = tabla.reset_index().to_dict(orient="records")
    nombres = _names(registros)
    tabla["nombre"] = [nombres[int(c)]["nombre"] for c in tabla.index]
    tabla["tasa_deslizamiento_pct"] = (100 * tabla.pop("deslizamiento_ocurrido")).round(1)
    tabla = tabla.reset_index()
    columnas = ["cluster", "nombre", "cantidad"] + FEATURES + ["tasa_deslizamiento_pct"]
    return tabla[columnas].round(2)


def relacion_objetivo(crudo, limpio, X, k=K_SISTEMA):
    """Prueba chi-cuadrado: ¿la tasa de deslizamiento cambia según el grupo?"""
    grupos = entrenar(X, k).labels_
    tabla = pd.crosstab(grupos, crudo.loc[limpio.index, "deslizamiento_ocurrido"].to_numpy())
    chi2, p, gl, _ = chi2_contingency(tabla)
    n = tabla.to_numpy().sum()
    v_cramer = float(np.sqrt(chi2 / (n * (min(tabla.shape) - 1))))
    return {"chi2": round(float(chi2), 2), "gl": int(gl), "p_valor": float(p),
            "v_cramer": round(v_cramer, 4)}


def evaluar(escenario="A"):
    crudo, limpio, X = cargar(escenario)
    return {
        "escenario": escenario,
        "chi2": relacion_objetivo(crudo, limpio, X),
        "registros": len(X),
        "por_k": metricas_por_k(X),
        "semillas": estabilidad_semillas(X),
        "submuestras": estabilidad_submuestras(limpio),
        "perfiles": perfiles(crudo, limpio, X),
        "tasa_general_pct": round(100 * crudo.loc[limpio.index, "deslizamiento_ocurrido"].mean(), 1),
    }


def carpeta(res, formato="escenario"):
    if res["escenario"] not in ESCENARIOS:
        raise ValueError("El escenario debe ser A o B")
    if formato == "actual":
        return Path(SALIDA) / "actual" / res["escenario"]
    return Path(SALIDA) / f"escenario_{res['escenario']}"


def guardar(res, formato="escenario"):
    salida = carpeta(res, formato)
    salida.mkdir(parents=True, exist_ok=True)
    res["por_k"].to_csv(salida / "kmeans_metricas_por_k.csv", index=False)
    res["semillas"].to_csv(salida / "kmeans_estabilidad_semillas.csv", index=False)
    res["submuestras"].to_csv(salida / "kmeans_estabilidad_submuestras.csv", index=False)
    res["perfiles"].to_csv(salida / "kmeans_perfiles_k4.csv", index=False)
    pd.DataFrame([res["chi2"]]).to_csv(salida / "kmeans_chi2_grupo_vs_deslizamiento.csv", index=False)


def graficar(res, formato="escenario"):
    salida = carpeta(res, formato)
    salida.mkdir(parents=True, exist_ok=True)
    azul, gris, naranja = "#2563eb", "#9ca3af", "#ea580c"
    t = res["por_k"]

    # Gráfico 4: cuatro métricas por K; el K del sistema resaltado
    fig, ejes = plt.subplots(2, 2, figsize=(11, 7))
    paneles = [("inercia_wcss", "Inercia (WCSS) — menor es mejor; buscar el 'codo'"),
               ("silhouette", "Silhouette — mayor es mejor (máx. 1)"),
               ("davies_bouldin", "Davies-Bouldin — menor es mejor"),
               ("calinski_harabasz", "Calinski-Harabasz — mayor es mejor")]
    for ax, (col, titulo) in zip(ejes.ravel(), paneles):
        ax.plot(t["k"], t[col], color=gris, marker="o", zorder=1)
        fila = t[t["k"] == K_SISTEMA].iloc[0]
        ax.scatter([K_SISTEMA], [fila[col]], color=naranja, s=90, zorder=2,
                   label=f"K = {K_SISTEMA} (usado por el sistema)")
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Número de grupos (K)")
        ax.set_xticks(list(t["k"]))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    ejes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Escenario {res['escenario']} — K-Means: cuatro métricas para elegir el número de grupos",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(salida / "grafico_4_kmeans_metricas_por_k.png", dpi=130)
    plt.close(fig)

    # Gráfico 5: estabilidad frente a submuestras, por K
    s = res["submuestras"]
    ks = sorted(s["k"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.5))
    datos = [s.loc[s["k"] == k, "ari_vs_modelo_completo"] for k in ks]
    caja = ax.boxplot(datos, patch_artist=True, widths=0.5)
    ax.set_xticks(range(1, len(ks) + 1), labels=[str(k) for k in ks])
    for k, parche in zip(ks, caja["boxes"]):
        parche.set_facecolor(naranja if k == K_SISTEMA else "#dbeafe")
        parche.set_edgecolor(naranja if k == K_SISTEMA else azul)
    for mediana in caja["medians"]:
        mediana.set_color("#111827")
    ax.axhline(0.8, color=gris, linestyle="--", linewidth=1)
    ax.set_xlim(0.5, len(ks) + 1.4)
    ax.text(len(ks) + 0.6, 0.8, "0,8 =\nmuy estable", va="center", ha="left",
            fontsize=8, color="#4b5563")
    ax.set_ylim(min(0.0, s["ari_vs_modelo_completo"].min() - 0.05), 1.05)
    ax.set_xlabel("Número de grupos (K)")
    ax.set_ylabel("ARI contra el modelo con todos los datos")
    ax.set_title(f"Escenario {res['escenario']} — estabilidad con 20 submuestras del 80 % "
                 "(escalado reajustado en cada una)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(salida / "grafico_5_kmeans_estabilidad.png", dpi=130)
    plt.close(fig)


def resumen_texto(res):
    t = res["por_k"].set_index("k")
    sem = res["semillas"]["ari_vs_semilla_42"]
    sub = res["submuestras"].groupby("k")["ari_vs_modelo_completo"].agg(["mean", "std", "min"])
    lineas = [
        f"Escenario {res['escenario']} — registros usados: {res['registros']}",
        f"Mejor K por Silhouette: {int(t['silhouette'].idxmax())} | "
        f"por Davies-Bouldin: {int(t['davies_bouldin'].idxmin())} | "
        f"por Calinski-Harabasz: {int(t['calinski_harabasz'].idxmax())}",
        f"K=4 -> Silhouette {t.loc[4, 'silhouette']:.4f}, Davies-Bouldin {t.loc[4, 'davies_bouldin']:.4f}",
        f"Estabilidad K=4 frente a 10 semillas: ARI mínimo {sem.min():.4f}, medio {sem.mean():.4f}",
        f"Chi-cuadrado grupo vs deslizamiento: chi2={res['chi2']['chi2']}, gl={res['chi2']['gl']}, "
        f"p={res['chi2']['p_valor']:.2e}, V de Cramer={res['chi2']['v_cramer']}",
        "Estabilidad frente a submuestras (ARI medio ± desv, mínimo):",
    ]
    for k, fila in sub.iterrows():
        lineas.append(f"  K={k}: {fila['mean']:.3f} ± {fila['std']:.3f} (mín {fila['min']:.3f})")
    return "\n".join(lineas)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    # Rutas fijas dentro del proyecto: no se aceptan carpetas externas por línea de comandos
    parser.add_argument("--scenario", choices=sorted(ESCENARIOS),
                        help="valida un solo escenario y guarda en resultados_evaluacion/actual/<A|B>")
    args = parser.parse_args()
    formato = "actual" if args.scenario else "escenario"
    for escenario in [args.scenario] if args.scenario else list(ESCENARIOS):
        res = evaluar(escenario)
        guardar(res, formato)
        graficar(res, formato)
        print(resumen_texto(res))
        print("Perfiles con K=4 (tasa general de deslizamiento:", res["tasa_general_pct"], "%):")
        print(res["perfiles"].to_string(index=False), "\n")


if __name__ == "__main__":
    main()
