import pandas as pd
import numpy as np

data = {
    "Ingreso":[800,1200,5000,4500,900,7000,6500,1500,2000,300,400,6000,5200,1000,1800,7500,4800,250,1300,5500],
    "Score":[45,60,85,80,50,90,88,65,70,30,35,92,87,55,68,95,82,25,62,89],
    "Gasto":[300,500,2500,2100,350,3000,2800,600,800,150,200,3200,2600,400,700,3500,2200,120,550,2700],
    "Antiguedad":[1,2,6,5,1,8,7,2,3,0.5,0.8,9,6,1.5,3,10,5,0.3,2,7]
}

df = pd.DataFrame(data)
df.head()
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)
df.corr()
df.std()
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

inertia = []
silhouette = []
K = range(2,6)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)
    silhouette.append(silhouette_score(X_scaled, kmeans.labels_))

# ---- MÉTODO DEL CODO ----
plt.figure()
plt.plot(K, inertia, marker='o')
plt.xlabel("Número de clusters")
plt.ylabel("Inercia")
plt.title("Método del Codo")
plt.savefig("metodo_codo.png")
plt.close()

# ---- SILHOUETTE ----
plt.figure()
plt.plot(K, silhouette, marker='o')
plt.xlabel("Número de clusters")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score vs Número de Clusters")
plt.savefig("silhouette.png")
plt.close()

from scipy.cluster.hierarchy import dendrogram, linkage

# Construcción del modelo jerárquico
linked = linkage(X_scaled, method='ward')

# ---- DENDROGRAMA ----
plt.figure(figsize=(10,6))
dendrogram(linked)
plt.title("Dendrograma - Clustering Jerárquico (Ward)")
plt.xlabel("Clientes")
plt.ylabel("Distancia")
plt.savefig("dendrograma.png")
plt.close()