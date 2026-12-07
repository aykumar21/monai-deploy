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

import logging
from pathlib import Path

from clip_operator import IntensityClipOperator
from gaussian_operator import GaussianOperator
from median_operator import MedianOperator
from sobel_operator import SobelOperator
from stage_writer_operator import StageWriterOperator

from monai.deploy.conditions import CountCondition
from monai.deploy.core import AppContext, Application


# Decorator support is not available in this version of the SDK, to be re-introduced later
# @resource(cpu=1)
# @env(pip_packages=["scikit-image >= 0.17.2"])
class App(Application):
    """This is a very basic application.

    This showcases the MONAI Deploy application framework.
    """

    # App's name. <class name>('App') if not specified.
    name = "simple_imaging_app"
    # App's description. <class docstring> if not specified.
    description = "This is a very simple application."
    # App's version. <git version tag> or '0.0.0' if not specified.
    version = "0.2.0"

    def compose(self):
        """Sobel -> Median -> IntensityClip -> Gaussian, with stage taps.

        Lab 1 modifications compared with the official 3-operator app:
          * MedianOperator now filters per channel with an explicit disk radius (default 2).
          * New IntensityClipOperator (percentile window + rescale) between Median and Gaussian.
          * GaussianOperator sigma is set here (1.0) instead of being hard-coded to 0.2.
          * StageWriterOperator taps the Sobel, Median and Clip outputs (one output port feeding two
            receivers), so the graph is a DAG rather than a straight line, and every stage can be
            inspected. Set the env var LAB1_STAGE_TAPS=0 to build the plain linear pipeline.
        """
        import os

        app_context: AppContext = Application.init_app_context(self.argv)
        sample_data_path = Path(app_context.input_path)
        output_data_path = Path(app_context.output_path)
        logging.info(f"sample_data_path: {sample_data_path}")

        sobel_op = SobelOperator(self, CountCondition(self, 1), input_path=sample_data_path, name="sobel_op")
        median_op = MedianOperator(self, radius=2, name="median_op")
        clip_op = IntensityClipOperator(self, low_pct=1.0, high_pct=99.5, name="clip_op")
        gaussian_op = GaussianOperator(self, output_folder=output_data_path, sigma=1.0, name="gaussian_op")

        self.add_flow(sobel_op, median_op, {("out1", "in1")})
        self.add_flow(median_op, clip_op, {("out1", "in1")})
        self.add_flow(clip_op, gaussian_op, {("out1", "in1")})

        if os.environ.get("LAB1_STAGE_TAPS", "1") != "0":
            stages = output_data_path / "stages"
            taps = [
                (sobel_op, "1_sobel.png"),
                (median_op, "2_median.png"),
                (clip_op, "3_clip.png"),
            ]
            for upstream, file_name in taps:
                writer = StageWriterOperator(
                    self, output_folder=stages, file_name=file_name, name=f"tap_{file_name.split('.')[0]}"
                )
                self.add_flow(upstream, writer, {("out1", "in1")})


if __name__ == "__main__":
    logging.info(f"Begin {__name__}")
    App().run()
    logging.info(f"End {__name__}")
