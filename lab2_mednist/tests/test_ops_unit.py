"""Unit tests for the Lab 2 operators' pure logic (no Holoscan graph needed)."""
import numpy as np
import pytest
from mednist_ops import MEDNIST_CLASSES, MedNISTInferenceOperator, apply_confidence_rule, list_input_images, record_to_text
from mednist_ops.inference_operator import resolve_model_file


def test_class_order_is_the_training_contract():
    assert MEDNIST_CLASSES == sorted(MEDNIST_CLASSES) == ["AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"]


def test_list_input_images_file_folder_and_errors(tmp_path):
    for n in ["b.jpeg", "a.png", "c.txt", "d.JPG"]:
        (tmp_path / n).write_bytes(b"x")
    assert [p.name for p in list_input_images(tmp_path)] == ["a.png", "b.jpeg", "d.JPG"]
    assert list_input_images(tmp_path / "b.jpeg") == [tmp_path / "b.jpeg"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        list_input_images(empty)
    with pytest.raises(FileNotFoundError):
        list_input_images(tmp_path / "missing")


def test_preprocess_equals_training_pipeline(tmp_path):
    """The deploy-time tensor must be identical to what LoadImage -> EnsureChannelFirst -> ScaleIntensity gave
    during training (this is the check that caught the transpose bug)."""
    from monai.transforms import Compose, EnsureChannelFirst, LoadImage, ScaleIntensity
    from PIL import Image

    rng = np.random.default_rng(1)
    arr = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    arr[:10, :] = 0  # asymmetric content, so a transpose cannot go unnoticed
    path = tmp_path / "x.png"
    Image.fromarray(arr).save(path)
    train = Compose([LoadImage(image_only=True), EnsureChannelFirst(channel_dim="no_channel"), ScaleIntensity()])(
        str(path))
    deploy = MedNISTInferenceOperator.preprocess(np.asarray(Image.open(path).convert("L")))
    assert np.allclose(np.asarray(train), deploy[0].numpy(), atol=1e-6)


def test_preprocess_matches_training_transform():
    arr = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    x = MedNISTInferenceOperator.preprocess(arr)
    assert tuple(x.shape) == (1, 1, 64, 64) and str(x.dtype) == "torch.float32"
    assert float(x.min()) == 0.0 and float(x.max()) == 1.0
    with pytest.raises(ValueError):
        MedNISTInferenceOperator.preprocess(np.zeros((64, 64, 3), dtype=np.uint8))


@pytest.mark.parametrize("conf,flag", [(0.95, False), (0.9, False), (0.8999, True), (0.2, True)])
def test_confidence_rule(conf, flag):
    rec = {"confidence": conf, "prediction": "CXR"}
    out = apply_confidence_rule(rec, 0.9)
    assert out["review_required"] is flag and out["confidence_threshold"] == 0.9
    assert "review_required" not in rec  # input record not mutated


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_confidence_rule_rejects_bad_threshold(bad):
    with pytest.raises(ValueError):
        apply_confidence_rule({"confidence": 0.5}, bad)


def test_resolve_model_file(tmp_path):
    (tmp_path / "model").mkdir()
    f = tmp_path / "model" / "classifier.zip"
    f.write_bytes(b"x")
    assert resolve_model_file(tmp_path) == f and resolve_model_file(f) == f
    (tmp_path / "other.ts").write_bytes(b"y")
    with pytest.raises(FileNotFoundError):
        resolve_model_file(tmp_path)


def test_record_to_text():
    t = record_to_text({"prediction": "Hand", "confidence": 0.5, "review_required": True})
    assert "Hand" in t and "REVIEW REQUIRED" in t and "not a diagnosis" in t
