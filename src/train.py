"""Train MobileNetV2 on the 16-class animal dataset.

usage (final model):
  python src/train.py --trainval
usage (experiment, keeps the epoch with the best validation accuracy):
  python src/train.py --config partial --aug strong --epochs 15

configs:  head    = only the new classifier trains (backbone frozen)
          partial = last 5 feature blocks (features[14:]) + classifier train   [default]
          full    = the whole network trains
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn

from common import build_model, train_tf, eval_tf, T

p = argparse.ArgumentParser()
p.add_argument("--config", default="partial", choices=["head", "partial", "full"])
p.add_argument("--first", type=int, default=None, help="first trainable feature block (overrides --config)")
p.add_argument("--aug", default="strong", choices=["medium", "strong"])
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--lr", type=float, default=None, help="backbone LR (head uses 3x)")
p.add_argument("--bs", type=int, default=32)
p.add_argument("--ls", type=float, default=0.1, help="label smoothing")
p.add_argument("--cw", action="store_true", help="weight the loss by inverse class frequency")
p.add_argument("--mix", action="store_true", help="MixUp / CutMix")
p.add_argument("--trainval", action="store_true", help="train on train+val and keep the last epoch (final model)")
p.add_argument("--weights", default=None, help="local ImageNet weights file (default: download torchvision's)")
p.add_argument("--cache", default="data/cache.pt")
p.add_argument("--extra", default=None, help="extra training images cache from prepare_extra.py (e.g. data/extra_train.pt)")
p.add_argument("--out", default="runs")
a = p.parse_args()

torch.manual_seed(0)
torch.set_num_threads(os.cpu_count())
device = "cuda" if torch.cuda.is_available() else "cpu"
d = torch.load(a.cache)
classes = d["classes"]
Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
if a.trainval:
    Xtr, ytr = torch.cat([Xtr, Xva]), torch.cat([ytr, yva])
if a.extra:  # extra photos (e.g. from images.cv) are added to training only
    ex = torch.load(a.extra)
    Xtr, ytr = torch.cat([Xtr, ex["X"]]), torch.cat([ytr, ex["y"]])
print(f"training images: {len(ytr)} | device: {device}")

model = build_model(len(classes), weights_path=a.weights).to(device)
first = a.first if a.first is not None else {"head": 19, "partial": 14, "full": 0}[a.config]
for i, blk in enumerate(model.features):
    for prm in blk.parameters():
        prm.requires_grad = i >= first
frozen, trainable = model.features[:first], model.features[first:]

lr = a.lr or {"head": 1e-3, "partial": 5e-4, "full": 3e-4}[a.config]
groups = [{"params": model.classifier.parameters(), "lr": lr * (1 if first >= 19 else 3)}]
if first < 19:
    groups.append({"params": trainable.parameters(), "lr": lr})
opt = torch.optim.AdamW(groups, weight_decay=1e-4)
steps = a.epochs * ((len(Xtr) + a.bs - 1) // a.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.15)
cnt = torch.bincount(ytr, minlength=len(classes)).float()
crit = nn.CrossEntropyLoss(weight=(cnt.mean() / cnt).to(device) if a.cw else None, label_smoothing=a.ls)
tf = train_tf(a.aug)
mixer = T.RandomChoice([T.MixUp(num_classes=len(classes), alpha=0.2),
                        T.CutMix(num_classes=len(classes), alpha=1.0)]) if a.mix else None


def forward(x):
    with torch.no_grad():  # frozen layers: no gradients, BatchNorm stays in eval mode
        h = frozen(x)
    h = trainable(h)
    return model.classifier(nn.functional.adaptive_avg_pool2d(h, 1).flatten(1))


@torch.no_grad()
def accuracy(X, y):
    model.eval()
    correct = 0
    for i in range(0, len(X), 64):
        correct += (forward(eval_tf(X[i:i + 64]).to(device)).argmax(1).cpu() == y[i:i + 64]).sum().item()
    return correct / len(X)


name = f"{a.config if a.first is None else 'from' + str(a.first)}_{a.aug}_e{a.epochs}" + \
       ("_cw" if a.cw else "") + ("_mix" if a.mix else "") + ("_trainval" if a.trainval else "") + ("_extra" if a.extra else "")
os.makedirs(a.out, exist_ok=True)
hist, best = [], -1.0
for ep in range(1, a.epochs + 1):
    t0 = time.time()
    model.eval(); trainable.train(); model.classifier.train()
    perm = torch.randperm(len(Xtr)); tl = tc = 0
    for i in range(0, len(Xtr), a.bs):
        idx = perm[i:i + a.bs]
        x = torch.stack([tf(img) for img in Xtr[idx]]); y = ytr[idx]
        yt = y
        if mixer is not None:
            x, yt = mixer(x, y)
        x, yt, y = x.to(device), yt.to(device), y.to(device)
        out = forward(x); loss = crit(out, yt)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tl += loss.item() * len(idx); tc += (out.argmax(1) == y).sum().item()
    va = accuracy(Xva, yva)
    hist.append({"epoch": ep, "train_loss": tl / len(Xtr), "train_acc": tc / len(Xtr), "val_acc": va,
                 "sec": round(time.time() - t0, 1)})
    note = " (val images are in training)" if a.trainval else ""
    print(f"epoch {ep:2d}  loss {tl / len(Xtr):.3f}  train acc {tc / len(Xtr):.3f}  val acc {va:.3f}{note}", flush=True)
    score = ep if a.trainval else va
    if score > best:
        best = score
        torch.save({"state_dict": model.state_dict(), "classes": classes, "args": vars(a), "epoch": ep}, f"{a.out}/{name}.pt")
json.dump({"name": name, "args": vars(a), "history": hist}, open(f"{a.out}/{name}.json", "w"), indent=1)
print("saved", f"{a.out}/{name}.pt")
