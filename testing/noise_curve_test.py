# ======================================================
# NEUROSENSE — NOISE SWEEP ANALYSIS
# ======================================================

import numpy as np
import torch
import matplotlib.pyplot as plt
from robust_test import model, X, y, evaluate

noise_levels = np.linspace(0, 0.2, 10)
accuracies = []

for n in noise_levels:
    X_noise = X + np.random.normal(0,n,X.shape).astype(np.float32)
    acc = evaluate(X_noise,y,f"Noise {n:.2f}")
    accuracies.append(acc)

plt.figure()
plt.plot(noise_levels, accuracies)
plt.xlabel("Noise Level")
plt.ylabel("Accuracy")
plt.title("Noise Robustness Curve")
plt.show()