"""Accuracy on the new-photo test set (data/extra_test.pt from prepare_extra.py), overall and per class.

usage: python src/evaluate_extra.py models/best_model.pt
"""
import argparse

import torch

from common import load_trained, eval_tf

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--cache", default="data/extra_test.pt")
a = p.parse_args()
model, names = load_trained(a.model)
d = torch.load(a.cache)
X, y = d["X"], d["y"]
with torch.no_grad():
    probs = torch.cat([model(eval_tf(X[i:i + 64])).softmax(1) for i in range(0, len(X), 64)])
pred = probs.argmax(1)
top3 = (probs.topk(3, 1).indices == y[:, None]).any(1).float().mean().item()
print(f"NEW-PHOTO TEST ACCURACY: {(pred == y).float().mean():.4f} ({(pred == y).sum().item()}/{len(y)})   top-3: {top3:.4f}")
for c in sorted(set(y.tolist())):
    k = y == c
    print(f"  {names[c]:10s} {(pred[k] == c).float().mean():.3f}  ({(pred[k] == c).sum().item()}/{k.sum().item()})")
