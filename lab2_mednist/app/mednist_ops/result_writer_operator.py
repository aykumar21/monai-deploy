"""Operator 4/4: Result writer. Writes machine-readable JSON (per image + run summary) and a text line."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from monai.deploy.core import ConditionType, Fragment, Operator, OperatorSpec

SCHEMA_VERSION = "1.0"


def record_to_text(record: dict) -> str:
    flag = "REVIEW REQUIRED" if record["review_required"] else "no review flag"
    return (f"{record['prediction']} (confidence {record['confidence']:.3f}, {flag}). "
            "Image-type classification for teaching only - not a diagnosis.")


class ResultWriterOperator(Operator):
    """Input ``checked`` (dict). Writes ``<output>/results/<image stem>.json`` for every image and keeps
    ``<output>/output.json`` up to date with a summary of the run so far. Optional output ``text`` (str) can
    feed the SDK's DICOMTextSRWriterOperator; it is not required to have a receiver.
    """

    def __init__(self, fragment: Fragment, *args, output_folder: Path, app_name: str, app_version: str, **kwargs):
        self._logger = logging.getLogger(f"{__name__}.{type(self).__name__}")
        self.output_folder = Path(output_folder)
        self.app_name, self.app_version = app_name, app_version
        self.results = []
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("checked")
        spec.output("text").condition(ConditionType.NONE)

    def compute(self, op_input, op_output, context):
        record = dict(op_input.receive("checked"))
        record["schema_version"] = SCHEMA_VERSION
        record["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.results.append(record)

        per_image = self.output_folder / "results"
        per_image.mkdir(parents=True, exist_ok=True)
        stem = Path(record["image"]).stem or f"image_{len(self.results)}"
        (per_image / f"{stem}.json").write_text(json.dumps(record, indent=2))

        summary = {
            "schema_version": SCHEMA_VERSION,
            "app": {"name": self.app_name, "version": self.app_version},
            "model_sha256": record["model_sha256"],
            "n_images": len(self.results),
            "n_review_required": sum(r["review_required"] for r in self.results),
            "results": self.results,
        }
        (self.output_folder / "output.json").write_text(json.dumps(summary, indent=2))
        self._logger.info(f"wrote {per_image / (stem + '.json')} (review_required={record['review_required']})")
        op_output.emit(record_to_text(record), "text")
