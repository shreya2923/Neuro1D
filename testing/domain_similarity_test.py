# =====================================================
# DATASET SIMILARITY CHECK (DATASET 1 vs DATASET 2)
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import pearsonr

# ================================
# LOAD DATASETS
# ================================

dataset1_path = "datasets_main/Tumor_E.csv"
dataset2_path = "datasets_main/Tumor_L.csv"

df1 = pd.read_csv(dataset1_path)
df2 = pd.read_csv(dataset2_path)

print("Dataset1 shape:", df1.shape)
print("Dataset2 shape:", df2.shape)

# ================================
# REMOVE LABEL COLUMN IF PRESENT
# ================================

if "Label" in df1.columns:
    df1 = df1.drop(columns=["Label"])

if "Label" in df2.columns:
    df2 = df2.drop(columns=["Label"])

X1 = df1.values
X2 = df2.values

# ================================
# COMPUTE MEAN SIGNAL
# ================================

mean1 = np.mean(X1, axis=0)
mean2 = np.mean(X2, axis=0)

# ================================
# COSINE SIMILARITY
# ================================

cos_sim = cosine_similarity([mean1], [mean2])[0][0]

# ================================
# PEARSON CORRELATION
# ================================

pearson_corr, _ = pearsonr(mean1, mean2)

print("\n==== DATASET SIMILARITY RESULTS ====")
print("Cosine Similarity:", round(cos_sim,4))
print("Pearson Correlation:", round(pearson_corr,4))

# ================================
# SIGNAL PLOT
# ================================

freq = np.linspace(1, 2, len(mean1))   # 1–2 GHz (101 points)

plt.figure(figsize=(8,5))

plt.plot(freq, mean1, label="Dataset 1", linewidth=2)
plt.plot(freq, mean2, label="Dataset 2", linewidth=2)

plt.xlabel("Frequency (GHz)")
plt.ylabel("S21 LogMag")
plt.title("Dataset Signal Comparison")

plt.legend()
plt.grid(True)

plt.show()

# ================================
# DIFFERENCE PLOT
# ================================

difference = np.abs(mean1 - mean2)

plt.figure(figsize=(8,5))

plt.plot(freq, difference, linewidth=2)

plt.xlabel("Frequency (GHz)")
plt.ylabel("Signal Difference")
plt.title("Dataset Difference Curve")

plt.grid(True)

plt.show()

print("\nSimilarity check completed.")