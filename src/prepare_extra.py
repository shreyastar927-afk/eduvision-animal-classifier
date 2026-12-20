"""Cache the extra photos listed in data/extra_photos.json (training half and new-photo test set).

usage: python src/prepare_extra.py --images_cv_extra notebooks/images_cv_extra \
           --animal_extra_train path/to/animal_extra_train --animals90 path/to/animals90/animals
Folders you don't have can be left out; their photos are skipped and counted.
"""
import argparse
import json
import os

import torch

from common import load_uint8

p = argparse.ArgumentParser()
p.add_argument("--list", default="data/extra_photos.json")
p.add_argument("--split", default="data/split.json")
p.add_argument("--images_cv_extra", default="notebooks/images_cv_extra")
p.add_argument("--animal_extra_train", default=None)
p.add_argument("--animals90", default=None)
a = p.parse_args()

classes = json.load(open(a.split))["classes"]
roots = {"images_cv_extra": a.images_cv_extra, "animal_extra_train": a.animal_extra_train, "animals90": a.animals90}
spec = json.load(open(a.list))
for part, out in [("train", "data/extra_train.pt"), ("test", "data/extra_test.pt")]:
    items, missing = [], 0
    for e in spec[part]:
        root = roots.get(e["source"])
        path = os.path.join(root, e["path"]) if root else None
        if path and os.path.exists(path):
            items.append((os.path.abspath(path), classes.index(e["class"])))
        else:
            missing += 1
    X, y = load_uint8(items, "")
    torch.save({"X": X, "y": y}, out)
    print(f"{part}: {len(y)} photos cached to {out}" + (f"  ({missing} not found, skipped)" if missing else ""))
