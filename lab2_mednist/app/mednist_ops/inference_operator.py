"""Operator 2/4: Inference. ``Image`` -> prediction record (class, confidence, probabilities, timing, model id)."""
import hashlib
import logging
import time
from pathlib import Path
from typing import Optional

from monai.deploy.core import AppContext, Fragment, Operator, OperatorSpec

# Class order is part of the model contract: it is the alphabetical folder order used at training time.
MEDNIST_CLASSES = ["AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"]
MODEL_SUFFIXES = (".ts", ".zip", ".pt", ".pth")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_model_file(model_path: Path) -> Path:
    """Accept either the model file itself or a folder that contains exactly one model file (any depth)."""
    model_path = Path(model_path)
    if model_path.is_file():
        return model_path
    if model_path.is_dir():
        found = sorted(p for p in model_path.rglob("*") if p.is_file() and p.suffix in MODEL_SUFFIXES)
        if len(found) == 1:
            return found[0]
        raise FileNotFoundError(f"expected exactly one model file under {model_path}, found {found}")
    raise FileNotFoundError(f"model path does not exist: {model_path}")


class MedNISTInferenceOperator(Operator):
    """Pre-processing + TorchScript inference + softmax.

    Input port ``image``: ``Image`` (H, W) greyscale, 64x64 for MedNIST.
    Output port ``prediction``: dict with image, prediction, confidence, probabilities, inference_time_ms,
    device, model_version, model_sha256.

    The model is taken from ``app_context.models`` when the SDK found one at the model path (this is what
    happens inside a MAP, where the packager places models under /opt/holoscan/models); otherwise it is loaded
    from ``model_path`` directly. The official operator ignored its ``model_path`` argument in that fallback
    and always used the module-level default path; this version uses the argument.
    """

    def __init__(
        self,
        fragment: Fragment,
        *args,
        app_context: AppContext,
        model_path: Path,
        model_name: Optional[str] = "",
        model_version: str = "1.0",
        **kwargs,
    ):
        import torch

        self._logger = logging.getLogger(f"{__name__}.{type(self).__name__}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_version = model_version
        model_name = (model_name or "").strip()

        if app_context.models:
            model_obj = app_context.models.get(model_name)
            self.model_file = Path(model_obj.path)
            self.model = model_obj.predictor  # torch.jit module, loaded in eval mode by the SDK
            source = "app_context.models"
        else:
            self.model_file = resolve_model_file(model_path)
            self.model = torch.jit.load(str(self.model_file), map_location=self.device).eval()
            source = "torch.jit.load"
        self.model_sha256 = file_sha256(self.model_file)
        # Warm-up: the first calls of a TorchScript module run the JIT profiling/optimisation passes and take
        # seconds; without this the first image's inference_time_ms would measure the JIT, not the model.
        with torch.inference_mode():
            for _ in range(2):
                self.model(torch.zeros(1, 1, 64, 64, device=self.device))
        self._logger.info(f"model {self.model_file} via {source}, sha256={self.model_sha256[:12]}, device={self.device}")
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("image")
        spec.output("prediction")

    @staticmethod
    def preprocess(arr):
        """Reproduce the *training-time* tensor exactly: (H, W) uint8 -> (1, 1, 64, 64) float32 in [0, 1].

        Training read files with ``monai.transforms.LoadImage``, whose PIL reader returns the array with the
        spatial axes reversed, i.e. ``np.asarray(PIL.Image).T``. The loader operator (like the official
        LoadPILOperator) reads with PIL directly, so the array must be transposed here, otherwise the model
        sees every image mirrored about the diagonal. On the held-out test split this one line is the
        difference between 99.8% and ~77% accuracy (see scripts/lab2_orientation_check.py).
        """
        import numpy as np
        from monai.transforms import Compose, EnsureChannelFirst, EnsureType, ScaleIntensity

        if arr.ndim != 2:
            raise ValueError(f"expected a 2-D greyscale image, got shape {arr.shape}")
        arr = np.ascontiguousarray(np.asarray(arr).T)  # PIL (H, W) -> LoadImage (W, H) layout used in training
        tf = Compose([EnsureChannelFirst(channel_dim="no_channel"), ScaleIntensity(), EnsureType()])
        return tf(arr)[None].float()  # (1, 1, W, H) float32

    def compute(self, op_input, op_output, context):
        import torch

        image = op_input.receive("image")
        arr = image.asnumpy()
        meta = image.metadata()
        if arr.shape != (64, 64):
            self._logger.warning(f"{meta.get('filename')}: shape {arr.shape} differs from the 64x64 training size")

        x = self.preprocess(arr).to(self.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        probs = torch.softmax(logits.float(), dim=1)[0].cpu().tolist()
        best = max(range(len(probs)), key=probs.__getitem__)

        record = {
            "image": meta.get("filename", ""),
            "prediction": MEDNIST_CLASSES[best],
            "confidence": round(float(probs[best]), 6),
            "probabilities": {c: round(float(p), 6) for c, p in zip(MEDNIST_CLASSES, probs)},
            "model_version": self.model_version,
            "model_sha256": self.model_sha256,
            "device": self.device.type,
            "inference_time_ms": round(elapsed_ms, 3),
        }
        self._logger.info(f"{record['image']}: {record['prediction']} ({record['confidence']:.4f})")
        op_output.emit(record, "prediction")
