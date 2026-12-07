"""Measure the effect of the PIL-vs-LoadImage layout on the reproduced MedNIST model, on the whole held-out
test split. Usage: lab2_orientation_check.py <MedNIST_dir> <split.json> <classifier.zip> <out.json>"""
import json
import sys

import numpy as np
import torch
from PIL import Image

CLASSES = ["AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"]
data_dir, split_file, model_file, out_file = sys.argv[1:5]
test = json.load(open(split_file))["test"]
model = torch.jit.load(model_file, map_location="cpu").eval()


def scale(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)  # same as monai ScaleIntensity


results = {"n_test_images": len(test)}
for name, transpose in [("pil_layout_as_official_app", False), ("loadimage_layout_as_training", True)]:
    probs, labels = [], []
    for i in range(0, len(test), 512):
        batch = test[i:i + 512]
        xs = []
        for rel in batch:
            a = np.asarray(Image.open(f"{data_dir}/{rel}").convert("L")).astype(np.float32)
            xs.append(scale(a.T if transpose else a))
            labels.append(CLASSES.index(rel.split("/")[0]))
        with torch.no_grad():
            probs.append(torch.softmax(model(torch.from_numpy(np.stack(xs))[:, None]), 1).numpy())
    p, y = np.concatenate(probs), np.array(labels)
    conf = p.max(1)
    results[name] = {"accuracy": round(float((p.argmax(1) == y).mean()), 4),
                     "mean_confidence": round(float(conf.mean()), 4),
                     "fraction_confidence_below_0.9": round(float((conf < 0.9).mean()), 4)}
    print(name, results[name], flush=True)
json.dump(results, open(out_file, "w"), indent=2)
