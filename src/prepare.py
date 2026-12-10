"""Create (or reuse) the train/val/test split and cache the resized images.

usage: python src/prepare.py --data path/to/dataset
       (dataset = folder with one sub-folder per class, e.g. animals_cat/, background/)
"""
import argparse
import json
import os

import torch

from common import make_split, load_uint8

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="dataset folder (one sub-folder per class)")
p.add_argument("--split", default="data/split.json", help="split file; reused if it exists")
p.add_argument("--cache", default="data/cache.pt")
a = p.parse_args()

if os.path.exists(a.split):
    split = json.load(open(a.split))
    print("using existing split:", a.split)
else:
    split = make_split(a.data)
    os.makedirs(os.path.dirname(a.split), exist_ok=True)
    json.dump(split, open(a.split, "w"))
    print("created split:", a.split)

out = {"classes": split["classes"]}
for k, tag in [("train", "tr"), ("val", "va"), ("test", "te")]:
    X, y = load_uint8(split[k], a.data)
    out["X" + tag], out["y" + tag] = X, y
    print(f"{k:5s} {len(y)} images")
torch.save(out, a.cache)
print("saved", a.cache)
