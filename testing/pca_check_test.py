# ======================================================
# NEUROSENSE DATASET SEPARABILITY CHECK (PCA)
# ======================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets_unseen")

POINTS = 101

datasets = {
    "Normal":0,
    "Hemorrhage":1,
    "Tumor":2,
    "Ischemia":3
}

X_all = []
y_all = []

print("\nLoading datasets...\n")

for name,label in datasets.items():

    path = os.path.join(DATA_DIR,f"{name}_NVL.csv")

    df = pd.read_csv(path)
    X = df.values.astype(np.float32)

    print(name, "samples:", len(X))

    # take subset for faster visualization
    X = X[:2000]

    X_all.append(X)
    y_all.append(np.full(len(X),label))

X = np.vstack(X_all)
y = np.concatenate(y_all)

print("\nTotal used for visualization:", len(X))

# ======================================================
# PCA REDUCTION
# ======================================================

print("\nRunning PCA...")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("Explained variance:", pca.explained_variance_ratio_)

# ======================================================
# PLOT
# ======================================================

colors = ["blue","red","green","purple"]
labels = list(datasets.keys())

plt.figure(figsize=(8,6))

for i,name in enumerate(labels):
    idx = (y == i)
    plt.scatter(
        X_pca[idx,0],
        X_pca[idx,1],
        s=6,
        alpha=0.5,
        label=name,
        color=colors[i]
    )

plt.title("NeuroSENSE Dataset Separability (PCA)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(True)

plt.show()