# ======================================================
# NEUROSENSE — FEATURE SPACE PCA VISUALIZATION
# ======================================================

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from robust_test import model, X, y, DEVICE

model.eval()

X_tensor = torch.from_numpy(X).unsqueeze(1).to(DEVICE)

with torch.no_grad():
    features = model.features(X_tensor).cpu().numpy()

features = features.reshape(features.shape[0], -1)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(features)

plt.figure()
plt.scatter(X_pca[:,0], X_pca[:,1], c=y, cmap="tab10", s=5)
plt.title("Feature Space PCA Projection")
plt.show()