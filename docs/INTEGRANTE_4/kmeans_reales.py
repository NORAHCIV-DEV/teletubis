from pathlib import Path

import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = REPO_ROOT / 'datos_reales' / 'georisk_bolivia_2024_2025_reanalisis.csv'
d = pd.read_csv(DATASET, encoding='utf-8-sig')
X=['precipitacion_24h_mm','precipitacion_3d_mm','precipitacion_7d_mm','pendiente_grados','elevacion_m','humedad_pct']
Z=StandardScaler().fit_transform(d[X])
for k in range(2,7):
    km=KMeans(k,n_init=10,random_state=42).fit(Z); print(k,round(silhouette_score(Z,km.labels_,sample_size=5000,random_state=42),3))
km=KMeans(4,n_init=10,random_state=42).fit(Z); d['c']=km.labels_
print(d.groupby('c')[X].mean().round(1).assign(n=d.c.value_counts().sort_index()))
print(pd.crosstab(d.ubicacion,d.c).to_string())
