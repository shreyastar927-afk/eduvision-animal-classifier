"""Predict the animal in one or more images: prints the class, its confidence and the top 3.

usage: python src/predict.py models/best_model.pt image1.jpg [image2.jpg ...] [--show]
"""
import argparse

import torch
from PIL import Image

from common import load_trained, preprocess_pil

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("images", nargs="+")
p.add_argument("--topk", type=int, default=3)
p.add_argument("--show", action="store_true", help="display each image with its prediction")
a = p.parse_args()

model, names = load_trained(a.model)
for path in a.images:
    img = Image.open(path)
    with torch.no_grad():
        probs = model(preprocess_pil(img)).softmax(1)[0]
    v, i = probs.topk(a.topk)
    print(f"{path}: {names[i[0]]} ({v[0]:.1%})  | top-{a.topk}: " +
          ", ".join(f"{names[j]} {s:.1%}" for s, j in zip(v.tolist(), i.tolist())))
    if a.show:
        import matplotlib.pyplot as plt
        plt.imshow(img.convert("RGB")); plt.axis("off")
        plt.title(f"{names[i[0]]} ({v[0]:.1%})"); plt.show()
