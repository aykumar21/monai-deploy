# Lab 1 extension: a fourth operator inserted between MedianOperator and GaussianOperator.
from monai.deploy.core import Fragment, Operator, OperatorSpec


def clip_and_rescale(data_in, low_pct: float = 1.0, high_pct: float = 99.5):
    """Clip intensities to the [low_pct, high_pct] percentile window and rescale to [0, 1].

    The Sobel magnitude of the sample image only reaches ~0.35, so the original pipeline wrote a PNG
    whose brightest pixel was 88/255. Percentile windowing is the standard way to normalise such a
    response (it ignores a few extreme pixels) before display or before a downstream model.
    """
    import numpy as np

    if not 0.0 <= low_pct < high_pct <= 100.0:
        raise ValueError(f"need 0 <= low_pct < high_pct <= 100, got {low_pct}, {high_pct}")
    arr = np.asarray(data_in, dtype=np.float64)
    lo, hi = np.percentile(arr, [low_pct, high_pct])
    if hi <= lo:  # constant image: nothing to stretch
        return np.zeros_like(arr)
    return (np.clip(arr, lo, hi) - lo) / (hi - lo)


class IntensityClipOperator(Operator):
    """Percentile intensity clipping + rescale to [0, 1].

    single input  ``in1``:  image array (H, W[, C]), any numeric dtype
    single output ``out1``: float64 array of the same shape with values in [0, 1]
    """

    def __init__(self, fragment: Fragment, *args, low_pct: float = 1.0, high_pct: float = 99.5, **kwargs):
        self.low_pct = float(low_pct)
        self.high_pct = float(high_pct)
        self.index = 0
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("in1")
        spec.output("out1")

    def compute(self, op_input, op_output, context):
        self.index += 1
        data_in = op_input.receive("in1")
        data_out = clip_and_rescale(data_in, self.low_pct, self.high_pct)
        print(
            f"{self.name}: window=[p{self.low_pct}, p{self.high_pct}], "
            f"in max={float(data_in.max()):.4f} -> out max={float(data_out.max()):.4f}"
        )
        op_output.emit(data_out, "out1")
