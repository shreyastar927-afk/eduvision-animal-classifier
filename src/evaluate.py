"""Evaluate a trained model on the held-out test split: accuracy, per-class report, confusion matrix,
and a gallery of unseen test images with predicted class + confidence.

usage: python src/evaluate.py models/best_model.pt
"""
import argparse
import json
import os
import random

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from common import load_trained, eval_tf

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--cache", default="data/cache.pt")
p.add_argument("--out", default="results")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

model, names = load_trained(a.model)
d = torch.load(a.cache)
X, y = d["Xte"], d["yte"]
with torch.no_grad():
    probs = torch.cat([model(eval_tf(X[i:i + 64])).softmax(1) for i in range(0, len(X), 64)])
conf, pred = probs.max(1)
acc = (pred == y).float().mean().item()
top3 = (probs.topk(3, 1).indices == y[:, None]).any(1).float().mean().item()
print(f"TEST ACCURACY: {acc:.4f} ({(pred == y).sum().item()}/{len(y)})   top-3: {top3:.4f}\n")
print(classification_report(y, pred, target_names=names, digits=3))
json.dump({"model": a.model, "test_acc": acc, "top3_acc": top3, "n_test": len(y),
           "report": classification_report(y, pred, target_names=names, digits=3, output_dict=True)},
          open(f"{a.out}/test_metrics.json", "w"), indent=1)

n = len(names)
cm = confusion_matrix(y, pred)
fig, ax = plt.subplots(figsize=(9, 8), facecolor="white")
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(n), names, rotation=60, ha="right"); ax.set_yticks(range(n), names)
for i in range(n):
    for j in range(n):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "#1f2937")
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Test confusion matrix — accuracy {acc:.1%}")
fig.tight_layout(); fig.savefig(f"{a.out}/confusion_matrix.png", dpi=130); plt.close(fig)

random.seed(7)
for fname, sel in [("test_predictions.png", random.sample(range(len(y)), 24)),
                   ("test_errors.png", (pred != y).nonzero().flatten().tolist())]:
    if not sel:
        continue
    cols = 6; rows = (len(sel) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9), facecolor="white", squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, k in zip(axs.flat, sel):
        ax.imshow(X[k].permute(1, 2, 0).numpy())
        ax.set_title(f"pred: {names[pred[k]]} ({conf[k]:.1%})\ntrue: {names[y[k]]}", fontsize=8.5,
                     color="#15803d" if pred[k] == y[k] else "#b91c1c")
    fig.tight_layout(); fig.savefig(f"{a.out}/{fname}", dpi=110); plt.close(fig)
print("saved results to", a.out)
