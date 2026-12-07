"""Integration test: run the whole Holoscan application on the bundled input and check its outputs."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from skimage.io import imread

APP_DIR = Path(__file__).resolve().parents[1] / "app"


def run_app(tmp_path, taps="1"):
    env = dict(os.environ, HOLOSCAN_INPUT_PATH=str(APP_DIR / "input"), HOLOSCAN_OUTPUT_PATH=str(tmp_path),
               LAB1_STAGE_TAPS=taps)
    proc = subprocess.run([sys.executable, str(APP_DIR / "app.py")], env=env, capture_output=True, text=True,
                          timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc


def test_app_writes_final_and_stage_images(tmp_path):
    run_app(tmp_path)
    final = imread(tmp_path / "final_output.png")
    src = imread(APP_DIR / "input" / "brain_mr_input.jpg")
    assert final.shape == src.shape[:2] + (3,) and final.dtype == np.uint8
    assert final.max() > 200  # contrast fixed by IntensityClipOperator (baseline max was 88)
    for name in ("1_sobel.png", "2_median.png", "3_clip.png"):
        assert (tmp_path / "stages" / name).is_file()


def test_linear_pipeline_without_taps(tmp_path):
    run_app(tmp_path, taps="0")
    assert (tmp_path / "final_output.png").is_file()
    assert not (tmp_path / "stages").exists()


def test_app_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run_app(a, taps="0")
    run_app(b, taps="0")
    assert np.array_equal(imread(a / "final_output.png"), imread(b / "final_output.png"))
