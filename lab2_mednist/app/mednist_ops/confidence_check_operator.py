"""Operator 3/4: Confidence check. Adds the human-review flag to a prediction record."""
from monai.deploy.core import Fragment, Operator, OperatorSpec


def apply_confidence_rule(record: dict, threshold: float) -> dict:
    """Return a copy of ``record`` with ``review_required`` (confidence < threshold) and the rule used."""
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    conf = float(record["confidence"])
    out = dict(record)
    out["confidence_threshold"] = threshold
    out["review_required"] = conf < threshold
    return out


class ConfidenceCheckOperator(Operator):
    """Input ``prediction`` (dict) -> output ``checked`` (dict + review_required, confidence_threshold)."""

    def __init__(self, fragment: Fragment, *args, threshold: float = 0.9, **kwargs):
        if not 0.0 < float(threshold) <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.threshold = float(threshold)
        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        spec.input("prediction")
        spec.output("checked")

    def compute(self, op_input, op_output, context):
        op_output.emit(apply_confidence_rule(op_input.receive("prediction"), self.threshold), "checked")
