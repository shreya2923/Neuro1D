# ======================================================
# NEUROSENSE — ROBUSTNESS / DOMAIN SHIFT TEST (FIXED)
# ======================================================

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ======================================================
# CONFIG
# ======================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets_unseen")

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "stable_v2", "neurosense_stable_v2.pth"
)

CLASS_MAP = {
    "Normal": 0,
    "Hemorrhage": 1,
    "Tumor": 2,
    "Ischemia": 3
}

# ======================================================
# MODEL (Exact same architecture)
# ======================================================

class NeuroSENSEStable(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 4)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ======================================================
# LOAD MODEL
# ======================================================

model = NeuroSENSEStable().to(DEVICE)
state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(state)
model.eval()

print("Model loaded.\n")

# ======================================================
# LOAD DATA (float32 enforced)
# ======================================================

X_all = []
y_all = []

for cname, label in CLASS_MAP.items():

    file_path = os.path.join(DATA_DIR, f"{cname}_NVL.csv")

    df = pd.read_csv(file_path)

    X = df.values.astype(np.float32)

    # SAME NORMALIZATION AS TRAINING
    X = (X - X.mean(axis=1, keepdims=True)) / (
        X.std(axis=1, keepdims=True) + 1e-8
    )

    y = np.full(len(X), label)

    X_all.append(X)
    y_all.append(y)

X = np.vstack(X_all).astype(np.float32)
y = np.concatenate(y_all)

# ======================================================
# DISTORTION FUNCTIONS (float32 safe)
# ======================================================

def add_noise(X, std=0.05):
    noise = np.random.normal(0, std, X.shape).astype(np.float32)
    return (X + noise).astype(np.float32)

def amplitude_scale(X, scale=1.05):
    return (X * scale).astype(np.float32)

def slight_warp(X, strength=0.02):
    warped = []
    for sample in X:
        shift = np.linspace(0, strength, len(sample)).astype(np.float32)
        warped.append(sample + shift)
    return np.array(warped, dtype=np.float32)

# ======================================================
# EVALUATION FUNCTION
# ======================================================

def evaluate(X, y, name):

    X_tensor = torch.from_numpy(X).unsqueeze(1).to(DEVICE)

    with torch.no_grad():
        logits = model(X_tensor)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    acc = (preds == y).mean()
    print(f"{name} Accuracy: {acc*100:.2f}%")
    return acc


# ======================================================
# BASELINE
# ======================================================

print("==== BASELINE PERFORMANCE ====")
evaluate(X, y, "Original Data")

# ======================================================
# GAUSSIAN NOISE TEST
# ======================================================

print("\n==== GAUSSIAN NOISE TEST ====")
X_noise = add_noise(X, std=0.05)
evaluate(X_noise, y, "Noise Added (5%)")

# ======================================================
# AMPLITUDE SCALING TEST
# ======================================================

print("\n==== AMPLITUDE SCALING TEST ====")
X_scale = amplitude_scale(X, scale=1.05)
evaluate(X_scale, y, "Scaled (+5%)")

# ======================================================
# FREQUENCY WARP TEST
# ======================================================

print("\n==== FREQUENCY WARP TEST ====")
X_warp = slight_warp(X, strength=0.02)
evaluate(X_warp, y, "Warped")

print("\nRobustness testing complete.")