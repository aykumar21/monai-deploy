"""Compare local vs MAP outputs (slide 30 Checkpoint 6, slide 32 'Local / MAP 不一致').

images <dir_a> <dir_b>   : every PNG present in both trees must be pixel-identical (prints max |diff|)
json <a.json> <b.json>   : same images, same predictions, same model checksum, probabilities within 1e-5
Exit code 0 = consistent, 1 = mismatch.
"""
import json
import sys
from pathlib import Path


def compare_images(a: Path, b: Path) -> bool:
    import numpy as np
    from PIL import Image

    names = sorted(p.relative_to(a) for p in a.rglob("*.png"))
    if not names:
        print(f"no PNG files under {a}")
        return False
    ok = True
    for rel in names:
        if not (b / rel).is_file():
            print(f"MISSING in {b}: {rel}")
            ok = False
            continue
        x = np.asarray(Image.open(a / rel)).astype(int)
        y = np.asarray(Image.open(b / rel)).astype(int)
        same = x.shape == y.shape and np.array_equal(x, y)
        diff = int(np.abs(x - y).max()) if x.shape == y.shape else -1
        print(f"{'OK ' if same else 'DIFF'} {rel}: shape={x.shape} max|diff|={diff}")
        ok &= same
    return ok


def compare_json(a: Path, b: Path, tol: float = 1e-5) -> bool:
    ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
    ok = ra["model_sha256"] == rb["model_sha256"]
    print(f"model_sha256 {'equal' if ok else 'DIFFERENT'}: {ra['model_sha256'][:12]} / {rb['model_sha256'][:12]}")
    if [r["image"] for r in ra["results"]] != [r["image"] for r in rb["results"]]:
        print("image lists differ")
        return False
    for x, y in zip(ra["results"], rb["results"]):
        dp = max(abs(x["probabilities"][k] - y["probabilities"][k]) for k in x["probabilities"])
        same = x["prediction"] == y["prediction"] and x["review_required"] == y["review_required"] and dp <= tol
        print(f"{'OK ' if same else 'DIFF'} {x['image']}: {x['prediction']}/{y['prediction']} max|dp|={dp:.2e} "
              f"time local={x['inference_time_ms']}ms map={y['inference_time_ms']}ms")
        ok &= same
    return ok


if __name__ == "__main__":
    mode, a, b = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    ok = compare_images(a, b) if mode == "images" else compare_json(a, b)
    print("CONSISTENT" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)
