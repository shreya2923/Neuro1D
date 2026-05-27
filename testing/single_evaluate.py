# ======================================================
# NEUROSENSE — EXTERNAL DATA CLASS DETECTION
# Majority Voting Inference (FINAL)
# ======================================================

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ======================================================
# CONFIG
# ======================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "model/stable_v2/neurosense_stable_v2.pth"

EXTERNAL_DATA = os.path.join("datasets_new", "Tumor_NVS.csv")   # <<< CHANGE FILE HERE

CLASS_MAP = {
    0: "Normal",
    1: "Hemorrhage",
    2: "Tumor",
    3: "Ischemia"
}

# ======================================================
# MODEL (MUST MATCH train_3.py EXACTLY)
# ======================================================

class NeuroSENSEStable(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1,32,7,padding=3),
            nn.GELU(),

            nn.Conv1d(32,64,5,padding=2),
            nn.GELU(),

            nn.Conv1d(64,128,3,padding=1),
            nn.GELU(),

            nn.AdaptiveAvgPool1d(8)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*8,128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128,4)
        )

    def forward(self,x):
        x = self.features(x)
        return self.classifier(x)

# ======================================================
# LOAD MODEL
# ======================================================

print("\nLoading NeuroSENSE model...")

model = NeuroSENSEStable().to(DEVICE)

state = torch.load(MODEL_PATH,
                   map_location=DEVICE,
                   weights_only=True)

model.load_state_dict(state)
model.eval()

print("✅ Model Loaded")

# ======================================================
# LOAD EXTERNAL DATA
# ======================================================

print("\nLoading external data:", EXTERNAL_DATA)

df = pd.read_csv(EXTERNAL_DATA)

X = df.values.astype(np.float32)

print("Total sweeps:", len(X))

# ======================================================
# ⭐ SAME NORMALIZATION AS TRAINING
# (VERY IMPORTANT)
# ======================================================

X = (X - X.mean(axis=1, keepdims=True)) / (
    X.std(axis=1, keepdims=True) + 1e-8
)

# ======================================================
# INFERENCE
# ======================================================

X_tensor = torch.tensor(X).unsqueeze(1).to(DEVICE)

with torch.no_grad():
    logits = model(X_tensor)
    probs = torch.softmax(logits, dim=1)
    preds = torch.argmax(probs, dim=1).cpu().numpy()

# ======================================================
# MAJORITY VOTING
# ======================================================

unique, counts = np.unique(preds, return_counts=True)

prediction_counts = dict(zip(unique, counts))

print("\nPrediction distribution:")

for cls, count in prediction_counts.items():
    print(f"{CLASS_MAP[cls]} : {count}")

# Majority class
majority_class = unique[np.argmax(counts)]
final_label = CLASS_MAP[majority_class]

confidence = counts.max() / counts.sum()

# ======================================================
# FINAL RESULT
# ======================================================

print("\n===================================")
print("NEUROSENSE DETECTION RESULT")
print("===================================")

print(f"Detected Class : {final_label}")
print(f"Confidence     : {confidence*100:.2f}%")

print("\n✅ Detection Complete")