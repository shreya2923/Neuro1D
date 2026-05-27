# ======================================================
# NEUROSENSE — CONFIDENCE ANALYSIS
# ======================================================

import torch
import numpy as np
from robust_test import model, X, y, DEVICE

X_tensor = torch.from_numpy(X).unsqueeze(1).to(DEVICE)

with torch.no_grad():
    logits = model(X_tensor)
    probs = torch.softmax(logits,dim=1).cpu().numpy()
    preds = np.argmax(probs,axis=1)

conf_correct = []
conf_wrong = []

for i in range(len(y)):
    if preds[i] == y[i]:
        conf_correct.append(probs[i][preds[i]])
    else:
        conf_wrong.append(probs[i][preds[i]])

print("Average Confidence (Correct):", np.mean(conf_correct))
print("Average Confidence (Wrong):", np.mean(conf_wrong))