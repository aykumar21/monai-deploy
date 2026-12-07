# Lab 1 extension: a sink operator used as a "tap" on any edge of the DAG, so the output of every
# stage can be inspected without changing the processing operators themselves.
from pathlib import Path

from monai.deploy.core import Fragment, Operator, OperatorSpec


def to_uint8(data):
    """Map an image array to uint8 for saving (float data in [0, 1] is scaled by 255)."""
    import numpy as np

    arr = np.asarray(data)
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float64)
    if arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


class StageWriterOperator(Operator):
    """Write whatever arrives on ``in1`` to ``<output_folder>/<file_name>`` (PNG). No output port."""

    def __init__(self, fragment: Fragment, *args, output_folder: Path, file_name: str, **kwargs):
        self.output_folder = Path(output_folder)
        self.file_name = file_name
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("in1")

    def compute(self, op_input, op_output, context):
        from skimage.io import imsave

        data = op_input.receive("in1")
        self.output_folder.mkdir(parents=True, exist_ok=True)
        path = self.output_folder / self.file_name
        imsave(path, to_uint8(data), check_contrast=False)
        print(f"{self.name}: wrote {path} shape={data.shape} dtype={data.dtype}")
