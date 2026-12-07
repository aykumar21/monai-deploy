"""Integration tests: run the 4-operator app as a process and check the JSON contract against direct inference."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from pathlib import Path
from PIL import Image

LAB2 = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get("MEDNIST_TEST_MODEL", LAB2 / "models" / "model" / "classifier.zip"))
pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason=f"model not found at {MODEL}")
REQUIRED = {"image", "prediction", "confidence", "probabilities", "model_version", "model_sha256", "device",
            "inference_time_ms", "confidence_threshold", "review_required", "schema_version", "timestamp_utc"}


def run_app(inp, out, **extra):
    env = dict(os.environ, HOLOSCAN_INPUT_PATH=str(inp), HOLOSCAN_MODEL_PATH=str(MODEL),
               HOLOSCAN_OUTPUT_PATH=str(out), **extra)
    p = subprocess.run([sys.executable, str(LAB2 / "app" / "app.py")], env=env, capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return json.loads((out / "output.json").read_text())


def test_single_image_schema_and_matches_direct_inference(tmp_path):
    img = LAB2 / "input" / "sample.jpeg"
    summary = run_app(img, tmp_path / "out")
    assert summary["n_images"] == 1
    rec = summary["results"][0]
    assert REQUIRED <= rec.keys()
    assert abs(sum(rec["probabilities"].values()) - 1.0) < 1e-4
    assert rec["confidence"] == max(rec["probabilities"].values())
    assert (tmp_path / "out" / "results" / "sample.json").is_file()
    assert len(list((tmp_path / "out" / "dicom_sr").glob("*.dcm"))) == 1

    # Same answer as calling the TorchScript model directly with the training-time preprocessing.
    assert rec["prediction"] == "ChestCT" and rec["confidence"] > 0.99
    m = torch.jit.load(str(MODEL), map_location="cpu").eval()
    a = np.asarray(Image.open(img).convert("L")).astype(np.float32)
    a = a.T  # training layout (monai LoadImage)
    x = torch.from_numpy(np.ascontiguousarray((a - a.min()) / (a.max() - a.min())))[None, None]
    with torch.no_grad():
        p = torch.softmax(m(x), 1)[0].numpy()
    assert np.allclose(list(rec["probabilities"].values()), p, atol=1e-5)


def test_batch_folder_and_review_flag(tmp_path):
    summary = run_app(LAB2 / "input_batch", tmp_path / "out", MEDNIST_DICOM_SR="0")
    files = sorted(p.name for p in (LAB2 / "input_batch").iterdir() if p.suffix == ".jpeg")
    assert [r["image"] for r in summary["results"]] == files
    assert summary["n_review_required"] == sum(r["confidence"] < 0.9 for r in summary["results"])
    assert not (tmp_path / "out" / "dicom_sr").exists()


def test_threshold_is_configurable(tmp_path):
    summary = run_app(LAB2 / "input" / "sample.jpeg", tmp_path / "out", MEDNIST_CONFIDENCE_THRESHOLD="1.0",
                      MEDNIST_DICOM_SR="0")
    rec = summary["results"][0]
    assert rec["confidence_threshold"] == 1.0 and rec["review_required"] == (rec["confidence"] < 1.0)
