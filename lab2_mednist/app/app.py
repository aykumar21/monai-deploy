"""MedNIST classifier refactored into four operators (Lab 2 extension, slide 25).

    ImageLoader --image--> MedNISTInference --prediction--> ConfidenceCheck --checked--> ResultWriter
                                                                                            |--text--> DICOM SR writer (SDK, optional)

Environment / CLI: HOLOSCAN_INPUT_PATH (file or folder), HOLOSCAN_MODEL_PATH (file or folder),
HOLOSCAN_OUTPUT_PATH. Optional: MEDNIST_CONFIDENCE_THRESHOLD (default 0.9), MEDNIST_DICOM_SR=0 to skip the
DICOM SR branch.
"""
import logging
import os
from pathlib import Path

from mednist_ops import ConfidenceCheckOperator, ImageLoaderOperator, MedNISTInferenceOperator, ResultWriterOperator
from mednist_ops.loader_operator import list_input_images

from monai.deploy.conditions import CountCondition
from monai.deploy.core import AppContext, Application

APP_VERSION = "2.0.0"
MODEL_VERSION = "1.0"


class App(Application):
    """MedNIST image-type classifier with a confidence check and a JSON result contract."""

    name = "mednist_classifier_4op"
    description = "MedNIST classifier: loader, inference, confidence check, result writer."
    version = APP_VERSION

    def compose(self):
        app_context: AppContext = Application.init_app_context(self.argv)
        input_path = Path(app_context.input_path)
        output_path = Path(app_context.output_path)
        model_path = Path(app_context.model_path)
        threshold = float(os.environ.get("MEDNIST_CONFIDENCE_THRESHOLD", "0.9"))
        n_images = len(list_input_images(input_path))
        logging.info(f"input={input_path} ({n_images} image(s)) model={model_path} output={output_path} "
                     f"threshold={threshold}")

        loader = ImageLoaderOperator(self, CountCondition(self, n_images), input_path=input_path, name="loader_op")
        infer = MedNISTInferenceOperator(self, app_context=app_context, model_path=model_path,
                                         model_version=MODEL_VERSION, name="inference_op")
        check = ConfidenceCheckOperator(self, threshold=threshold, name="confidence_op")
        writer = ResultWriterOperator(self, output_folder=output_path, app_name=self.name, app_version=APP_VERSION,
                                      name="result_writer_op")

        self.add_flow(loader, infer, {("image", "image")})
        self.add_flow(infer, check, {("prediction", "prediction")})
        self.add_flow(check, writer, {("checked", "checked")})

        if os.environ.get("MEDNIST_DICOM_SR", "1") != "0":
            # Reuse the SDK's DICOM SR writer unchanged - the same operator the official example uses.
            from monai.deploy.operators.dicom_text_sr_writer_operator import (DICOMTextSRWriterOperator,
                                                                              EquipmentInfo, ModelInfo)

            sr = DICOMTextSRWriterOperator(
                self,
                copy_tags=False,
                model_info=ModelInfo("MONAI WG Trainer", "MEDNIST Classifier", MODEL_VERSION, "1234"),
                equipment_info=EquipmentInfo(manufacturer="MONAI Deploy App SDK", manufacturer_model="DICOM SR Writer"),
                custom_tags={"SeriesDescription": "Not for clinical use. The result is for research use only."},
                output_folder=output_path / "dicom_sr",
                name="dicom_sr_op",
            )
            self.add_flow(writer, sr, {("text", "text")})


if __name__ == "__main__":
    App().run()
