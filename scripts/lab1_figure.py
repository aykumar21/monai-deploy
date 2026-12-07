"""Build the Lab 1 comparison figure from the saved baseline / modified outputs."""
import sys
from pathlib import Path

import matplotlib
import numpy as np
from skimage.io import imread

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else "lab1_simple_imaging")
res = root / "results"
panels = [
    ("Input", root / "app/input/brain_mr_input.jpg"),
    ("Baseline output\n(Sobel→Median→Gaussian)", res / "baseline/final_output.png"),
    ("Modified: 1 Sobel", res / "modified/stages/1_sobel.png"),
    ("Modified: 2 Median (r=2)", res / "modified/stages/2_median.png"),
    ("Modified: 3 Clip p1–p99.5", res / "modified/stages/3_clip.png"),
    ("Modified output\n(…→Gaussian σ=1)", res / "modified/final_output.png"),
]
fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 4.0))
for ax, (title, path) in zip(axes, panels):
    img = imread(path)
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"{title}\nmax={int(np.max(img))}, mean={np.mean(img):.1f}", fontsize=9)
    ax.axis("off")
fig.tight_layout()
out = res / "lab1_comparison.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)
