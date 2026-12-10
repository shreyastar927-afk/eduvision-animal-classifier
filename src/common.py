"""Shared helpers: class list, dataset split, preprocessing, augmentation, model builder."""
import os
import json
import glob
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision.transforms import v2 as T
from PIL import Image

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics


def make_split(data_root, seed=42, val=0.15, test=0.15):
    """Stratified train/val/test split by class folder. File paths are stored relative to data_root."""
    classes = sorted(d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d)))
    rng = random.Random(seed)
    split = {"classes": classes, "train": [], "val": [], "test": []}
    for ci, c in enumerate(classes):
        files = sorted(os.path.relpath(f, data_root) for f in glob.glob(os.path.join(data_root, c, "*")))
        rng.shuffle(files)
        n = len(files)
        nt, nv = round(n * test), round(n * val)
        split["test"] += [(f, ci) for f in files[:nt]]
        split["val"] += [(f, ci) for f in files[nt:nt + nv]]
        split["train"] += [(f, ci) for f in files[nt + nv:]]
    return split


def load_uint8(items, data_root, size=IMG_SIZE):
    """Decode, convert to RGB and resize once to size x size; keep uint8 tensors in memory."""
    X = torch.empty(len(items), 3, size, size, dtype=torch.uint8)
    for i, (f, _) in enumerate(items):
        im = Image.open(os.path.join(data_root, f)).convert("RGB").resize((size, size), Image.BICUBIC)
        X[i] = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
    y = torch.tensor([c for _, c in items])
    return X, y


def train_tf(strength="strong"):
    """Training-time augmentation (applied to uint8 tensors, then normalised)."""
    aug = [T.RandomResizedCrop(IMG_SIZE, scale=(0.6 if strength == "medium" else 0.4, 1.0), antialias=True),
           T.RandomHorizontalFlip(),
           T.RandomRotation(15),
           T.ColorJitter(0.3, 0.3, 0.3, 0.05)]
    if strength == "strong":
        aug += [T.RandomGrayscale(0.1)]
    aug += [T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)]
    if strength == "strong":
        aug += [T.RandomErasing(0.25)]
    return T.Compose(aug)


eval_tf = T.Compose([T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])


def build_model(n_classes, pretrained=True, weights_path=None, dropout=0.2):
    """MobileNetV2 with a new classifier head.
    pretrained=True downloads torchvision's official ImageNet weights (IMAGENET1K_V1);
    weights_path loads ImageNet weights from a local file instead (torchvision layout)."""
    if weights_path:
        m = torchvision.models.mobilenet_v2()
        m.load_state_dict(torch.load(weights_path, map_location="cpu"))
    else:
        m = torchvision.models.mobilenet_v2(weights="IMAGENET1K_V1" if pretrained else None)
    m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.last_channel, n_classes))
    return m


def load_trained(path):
    """Load a trained checkpoint saved by train.py -> (model in eval mode, class names)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, [c.replace("animals_", "") for c in ck["classes"]]


def preprocess_pil(img):
    """Inference preprocessing for one PIL image -> 1x3x224x224 float tensor."""
    im = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    return eval_tf(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)).unsqueeze(0)
