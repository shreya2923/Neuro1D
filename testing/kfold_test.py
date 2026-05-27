# ======================================================
# NEUROSENSE — 5-FOLD CROSS VALIDATION
# ======================================================

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = "datasets_nanovna_domain"
BATCH_SIZE = 256
EPOCHS = 25
LR = 3e-4

CLASS_MAP = {
    "Normal": 0,
    "Hemorrhage": 1,
    "Tumor": 2,
    "Ischemia": 3
}

# ---------- Load Data ----------
X_all, y_all = [], []

for cname, label in CLASS_MAP.items():
    df = pd.read_csv(os.path.join(DATA_DIR, f"{cname}_NV.csv"))
    X = df.values.astype(np.float32)
    X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True)+1e-8)
    y = np.full(len(X), label)
    X_all.append(X)
    y_all.append(y)

X = np.vstack(X_all)
y = np.concatenate(y_all)

# ---------- Dataset ----------
class S21Dataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return torch.tensor(self.X[i]).unsqueeze(0), torch.tensor(self.y[i])

# ---------- Model ----------
class NeuroSENSEStable(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1,32,7,padding=3), nn.GELU(),
            nn.Conv1d(32,64,5,padding=2), nn.GELU(),
            nn.Conv1d(64,128,3,padding=1), nn.GELU(),
            nn.AdaptiveAvgPool1d(8)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*8,128), nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128,4)
        )
    def forward(self,x):
        return self.classifier(self.features(x))

# ---------- K-Fold ----------
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_acc = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X,y)):
    print(f"\nFold {fold+1}")
    model = NeuroSENSEStable().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(S21Dataset(X[train_idx], y[train_idx]), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(S21Dataset(X[val_idx], y[val_idx]), batch_size=BATCH_SIZE)

    for epoch in range(EPOCHS):
        model.train()
        for xb,yb in train_loader:
            xb,yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    correct,total = 0,0
    with torch.no_grad():
        for xb,yb in val_loader:
            xb,yb = xb.to(DEVICE), yb.to(DEVICE)
            preds = model(xb).argmax(1)
            correct += (preds==yb).sum().item()
            total += yb.size(0)

    acc = correct/total
    fold_acc.append(acc)
    print("Validation Accuracy:", acc*100)

print("\nAverage Accuracy:", np.mean(fold_acc)*100)