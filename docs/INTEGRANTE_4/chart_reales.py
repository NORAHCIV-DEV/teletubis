from pathlib import Path

import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = REPO_ROOT / 'datos_reales' / 'georisk_bolivia_2024_2025_reanalisis.csv'
d = pd.read_csv(DATASET, encoding='utf-8-sig')
X=['precipitacion_24h_mm','precipitacion_3d_mm','precipitacion_7d_mm','pendiente_grados','elevacion_m','humedad_pct']
d['c']=KMeans(4,n_init=10,random_state=42).fit_predict(StandardScaler().fit_transform(d[X]))
g=d.groupby('c')[X].mean(); n=d.c.value_counts()
names={0:'Lluvia intensa y húmeda',1:'Altiplano seco y frío',2:'Valle seco',3:'Ladera húmeda y empinada'}
ordr=[0,3,1,2]
fig,ax=plt.subplots(1,3,figsize=(11,4.2),dpi=200)
cols=['#087F80','#D9722A','#526876','#102B3B']
for a,(v,t) in zip(ax,[('precipitacion_7d_mm','Lluvia 7 días (mm)'),('elevacion_m','Elevación (m)'),('humedad_pct','Humedad relativa (%)')]):
    vals=[g.loc[i,v] for i in ordr]
    a.barh([f"{names[i]}\n(n={n[i]:,})".replace(',','.') for i in ordr],vals,color=cols)
    a.invert_yaxis(); a.set_title(t,fontsize=11,fontweight='bold',loc='left')
    for y,x in enumerate(vals): a.text(x,y,(f" {x:,.0f}" if v=='elevacion_m' else f" {x:.1f}".replace('.',',')).replace(',','.') if v=='elevacion_m' else f" {x:.1f}".replace('.',','),va='center',fontsize=9)
    a.spines[['top','right']].set_visible(False); a.tick_params(labelsize=8)
    if a is not ax[0]: a.set_yticklabels([])
fig.text(0.01,0.01,"Fuente: NASA POWER y Open-Meteo, 14 ubicaciones, 2024-2025 (10.150 filas). K-Means K=4, semilla 42. Sin etiquetas de deslizamiento.",fontsize=7,color='#526876')
plt.tight_layout(rect=(0,0.04,1,1)); plt.savefig('06_kmeans_datos_reales.png'); print('ok')
