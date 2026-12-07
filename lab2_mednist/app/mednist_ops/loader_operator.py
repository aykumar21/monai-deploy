"""Operator 1/4: Loader. File path -> greyscale ``Image`` domain object (one image per compute call)."""
import logging
from pathlib import Path
from typing import List

from monai.deploy.core import Fragment, Image, Operator, OperatorSpec

IMAGE_SUFFIXES = (".jpeg", ".jpg", ".png")


def list_input_images(input_path: Path) -> List[Path]:
    """Return the image files to process, in a stable order.

    The official LoadPILOperator used ``next(folder.glob("*.*"))``, i.e. only the *first* file of a folder,
    and in filesystem order. Here a single file is processed as-is and a folder yields every supported
    image, sorted by name, so the same input folder always gives the same outputs in the same order.
    """
    input_path = Path(input_path)
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if files:
            return files
        raise FileNotFoundError(f"no {IMAGE_SUFFIXES} images in {input_path}")
    raise FileNotFoundError(f"input path does not exist: {input_path}")


class ImageLoaderOperator(Operator):
    """Loads one image per compute() call.

    Output port ``image``: ``Image`` with a (H, W) uint8 array and metadata {"filename", "path", "index",
    "total"}. Use ``CountCondition(len(list_input_images(path)))`` so the graph ticks once per file.
    """

    def __init__(self, fragment: Fragment, *args, input_path: Path, **kwargs):
        self._logger = logging.getLogger(f"{__name__}.{type(self).__name__}")
        self.files = list_input_images(input_path)
        self.index = 0
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.output("image")

    def compute(self, op_input, op_output, context):
        import numpy as np
        from PIL import Image as PILImage

        if self.index >= len(self.files):  # CountCondition should prevent this; be explicit anyway
            raise RuntimeError("loader called more times than there are input files")
        path = self.files[self.index]
        with PILImage.open(path) as im:
            arr = np.asarray(im.convert("L"))  # greyscale, as in the training transforms
        meta = {"filename": path.name, "path": str(path), "index": self.index, "total": len(self.files)}
        self._logger.info(f"loaded {path.name} shape={arr.shape} dtype={arr.dtype} ({self.index + 1}/{len(self.files)})")
        self.index += 1
        op_output.emit(Image(arr, metadata=meta), "image")
