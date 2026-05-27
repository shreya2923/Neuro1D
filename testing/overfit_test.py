# ======================================================
# NEUROSENSE — OVERFITTING CHECK (NO RETRAINING)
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

TRAIN_DATA_DIR = os.path.join(BASE_DIR, "datasets_nanovna_domain")
VAL_DATA_DIR   = os.path.join(BASE_DIR, "datasets_unseen")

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
# MODEL (EXACT SAME ARCHITECTURE)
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

print("Model loaded successfully.\n")

# ======================================================
# DATA LOADER
# ======================================================

def load_dataset(data_dir):

    X_all = []
    y_all = []

    for cname, label in CLASS_MAP.items():

        file_path = os.path.join(data_dir, f"{cname}_NV.csv")

        # For unseen dataset filenames (NVL)
        if not os.path.exists(file_path):
            file_path = os.path.join(data_dir, f"{cname}_NVL.csv")

        df = pd.read_csv(file_path)

        X = df.values.astype(np.float32)

        # SAME NORMALIZATION AS TRAINING
        X = (X - X.mean(axis=1, keepdims=True)) / (
            X.std(axis=1, keepdims=True) + 1e-8
        )

        y = np.full(len(X), label)

        X_all.append(X)
        y_all.append(y)

    X_all = np.vstack(X_all)
    y_all = np.concatenate(y_all)

    return X_all, y_all


# ======================================================
# EVALUATION FUNCTION
# ======================================================

def evaluate(data_dir, name):

    X, y = load_dataset(data_dir)

    X_tensor = torch.tensor(X).unsqueeze(1).to(DEVICE)

    with torch.no_grad():
        logits = model(X_tensor)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    accuracy = (preds == y).mean()

    print(f"{name} Accuracy: {accuracy*100:.2f}%")
    return accuracy


# ======================================================
# CHECK OVERFITTING
# ======================================================

train_acc = evaluate(TRAIN_DATA_DIR, "Training Data")
val_acc   = evaluate(VAL_DATA_DIR,   "Validation Data")

gap = train_acc - val_acc

print("\n====================================")
print(f"Accuracy Gap: {gap*100:.2f}%")
print("====================================")

if gap > 0.05:
    print("⚠ Possible Overfitting Detected (Gap > 5%)")
else:
    print("✅ No Significant Overfitting Detected")