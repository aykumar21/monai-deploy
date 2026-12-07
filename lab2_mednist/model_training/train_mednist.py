"""Reproduce the MedNIST classifier (classifier.zip) used by the MONAI Deploy MedNIST example.

The course's prebuilt `mednist_classifier_data.zip` is on an access-controlled Google Drive, so the model
is rebuilt with the recipe from the SDK tutorial notebooks/tutorials/02_mednist_app.ipynb:
DenseNet121(spatial_dims=2, in_channels=1, out_channels=6), the same transforms
(EnsureChannelFirst(no_channel) -> ScaleIntensity -> random rotate/flip/zoom) and the same alphabetical
class order. That keeps the *model contract* (input 1x64x64 float in [0,1], 6 logits, class order) identical
to the official classifier.zip, so the deploy app does not change.

Differences from the notebook (documented in the report): a stratified 80/10/10 train/val/test split with
a fixed seed (the notebook trains on everything and never evaluates), lr 1e-4 instead of 1e-5 and 1 epoch
instead of 5, because training ran on a 2-core CPU (the loss had already fallen to ~0.02 after 300 steps).

Usage: python train_mednist.py <MedNIST_dir> <out_dir> [epochs]
"""
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch
from monai.networks.nets import DenseNet121
from monai.transforms import (Compose, EnsureChannelFirst, EnsureType, LoadImage, RandFlip, RandRotate, RandZoom,
                              ScaleIntensity)

SEED = 0
data_dir, out_dir = sys.argv[1], sys.argv[2]
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 1
os.makedirs(out_dir, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count() or 1)

subdirs = sorted(glob.glob(f"{data_dir}/*/"))
class_names = [os.path.basename(sd[:-1]) for sd in subdirs]
assert class_names == ["AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"], class_names

split = {"train": [], "val": [], "test": []}
for label, sd in enumerate(subdirs):
    files = sorted(glob.glob(f"{sd}/*.jpeg"))
    random.Random(SEED + label).shuffle(files)
    n = len(files); n_val = n_test = n // 10
    split["test"] += [(f, label) for f in files[:n_test]]
    split["val"] += [(f, label) for f in files[n_test:n_test + n_val]]
    split["train"] += [(f, label) for f in files[n_test + n_val:]]
with open(os.path.join(out_dir, "split.json"), "w") as fp:
    json.dump({k: [os.path.relpath(f, data_dir) for f, _ in v] for k, v in split.items()}, fp)

train_tf = Compose([LoadImage(image_only=True), EnsureChannelFirst(channel_dim="no_channel"), ScaleIntensity(),
                    RandRotate(range_x=np.pi / 12, prob=0.5, keep_size=True), RandFlip(spatial_axis=0, prob=0.5),
                    RandZoom(min_zoom=0.9, max_zoom=1.1, prob=0.5), EnsureType()])
eval_tf = Compose([LoadImage(image_only=True), EnsureChannelFirst(channel_dim="no_channel"), ScaleIntensity(),
                   EnsureType()])


class DS(torch.utils.data.Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, y = self.items[i]
        return torch.as_tensor(self.tf(f)).float(), y


def loader(name, tf, shuffle, bs):
    return torch.utils.data.DataLoader(DS(split[name], tf), batch_size=bs, shuffle=shuffle, num_workers=1,
                                       generator=torch.Generator().manual_seed(SEED))


net = DenseNet121(spatial_dims=2, in_channels=1, out_channels=6)
opt = torch.optim.Adam(net.parameters(), 1e-4)
loss_fn = torch.nn.CrossEntropyLoss()


def evaluate(name):
    net.eval(); conf = np.zeros((6, 6), dtype=int)
    with torch.no_grad():
        for x, y in loader(name, eval_tf, False, 256):
            p = net(x).argmax(1)
            for t, q in zip(y.tolist(), p.tolist()):
                conf[t, q] += 1
    return float(np.trace(conf) / conf.sum()), conf


log = {"class_names": class_names, "sizes": {k: len(v) for k, v in split.items()}, "epochs": []}
t0 = time.time()
for ep in range(1, epochs + 1):
    net.train(); losses = []
    for i, (x, y) in enumerate(loader("train", train_tf, True, 64)):
        opt.zero_grad(); loss = loss_fn(net(x), y); loss.backward(); opt.step(); losses.append(loss.item())
        if i % 100 == 0:
            print(f"epoch {ep} step {i} loss {np.mean(losses[-100:]):.4f} t={time.time()-t0:.0f}s", flush=True)
    val_acc, _ = evaluate("val")
    log["epochs"].append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_acc": val_acc})
    print(f"== epoch {ep}: train_loss={np.mean(losses):.4f} val_acc={val_acc:.4f}", flush=True)

test_acc, conf = evaluate("test")
log.update(test_acc=test_acc, test_confusion=conf.tolist(), train_seconds=round(time.time() - t0),
           torch=torch.__version__)
print(f"== test_acc={test_acc:.4f}\n{conf}", flush=True)
net.eval()
torch.jit.script(net).save(os.path.join(out_dir, "classifier.zip"))
with open(os.path.join(out_dir, "training_log.json"), "w") as fp:
    json.dump(log, fp, indent=2)
print("saved", os.path.join(out_dir, "classifier.zip"))
