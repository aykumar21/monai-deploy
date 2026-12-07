# Copyright 2021 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from monai.deploy.core import Fragment, Operator, OperatorSpec


# If `pip_packages` is specified, the definition will be aggregated with the package dependency list of other
# operators and the application in packaging time.
# @md.env(pip_packages=["scikit-image >= 0.17.2"])
def median_per_channel(data_in, radius: int = 2):
    """Median-filter each colour channel independently with a 2-D disk footprint.

    The original operator called ``skimage.filters.median(data_in)`` on an (H, W, 3) array. With no
    footprint, scikit-image builds a 3-D 3x3x3 structuring element, so the "median" also mixed values
    across the colour axis. Filtering channel by channel with a 2-D disk keeps channels separate and
    makes the kernel size an explicit, tunable parameter.
    """
    import numpy as np
    from skimage.filters import median
    from skimage.morphology import disk

    if radius < 1:
        raise ValueError(f"median radius must be >= 1, got {radius}")
    footprint = disk(radius)
    if data_in.ndim == 2:
        return median(data_in, footprint=footprint)
    if data_in.ndim != 3:
        raise ValueError(f"expected (H, W) or (H, W, C) image, got shape {data_in.shape}")
    return np.stack([median(data_in[..., c], footprint=footprint) for c in range(data_in.shape[-1])], axis=-1)


class MedianOperator(Operator):
    """This Operator implements a noise reduction.

    The algorithm is based on the median operator.
    It ingests a single input and provides a single output, both are in-memory image arrays.

    Lab 1 modification: per-channel 2-D median with a configurable disk radius (``radius`` param,
    default 2, i.e. a 5x5 disk) instead of the implicit 3x3x3 footprint.
    """

    # Define __init__ method with super().__init__() if you want to override the default behavior.
    def __init__(self, fragment: Fragment, *args, radius: int = 2, **kwargs):
        """Create an instance to be part of the given application (fragment).

        Args:
            fragment (Fragment): The instance of Application class which is derived from Fragment
        """

        self.index = 0
        self.radius = int(radius)

        # Need to call the base class constructor last
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("in1")
        spec.output("out1")

    def compute(self, op_input, op_output, context):
        self.index += 1
        print(f"Number of times operator {self.name} whose class is defined in {__name__} called: {self.index}")
        data_in = op_input.receive("in1")
        data_out = median_per_channel(data_in, self.radius)
        print(f"{self.name}: median radius={self.radius}, in {data_in.shape} {data_in.dtype} -> out {data_out.dtype}")
        op_output.emit(data_out, "out1")
