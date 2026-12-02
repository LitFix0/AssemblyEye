"""Single entry point for the verification rules: picks the rule set that matches the product spec."""
import numpy as np

from app.schemas.inspection import Detection, Finding, Status
from app.schemas.spec import ProductSpec
from app.services.verification.count_rules import band_of, verify_counts
from app.services.verification.splicing import verify_splicing


def verify_product(detections: list[Detection], spec: ProductSpec,
                   image_bgr: np.ndarray | None = None) -> tuple[Status, list[Finding]]:
    """Pure function of its inputs: same detections + spec + image -> same decision.

    Count-only products (screw_bag) never look at pixels. Splicing needs the image because the cable
    colour is read from pixels; passing none is an error, not a silent skip.

    If NOTHING usable was detected (every box is below the review threshold, or there are none), the result
    is REVIEW, not a pile of confident MISSING failures: an empty result says more about the image or the
    detector (wrong picture, covered lens, failed model) than about the assembly. A person must look.
    """
    if spec.splicing is not None and image_bgr is None:
        raise ValueError("splicing verification needs the image (cable colour is read from pixels)")
    if not any(band_of(d, spec) != "ignored" for d in detections):
        best = max((d.confidence for d in detections), default=None)
        return Status.REVIEW, [Finding(
            code="NO_DETECTIONS", status=Status.REVIEW, class_name="(none)",
            message=("No parts were detected with enough confidence to judge this assembly. Wrong image, "
                     "covered lens or a detector failure are possible; check the image by eye."),
            evidence={"boxes_below_review_threshold": len(detections),
                      "best_confidence": None if best is None else round(best, 3)})]
    if spec.splicing is not None:
        return verify_splicing(detections, spec, image_bgr)
    return verify_counts(detections, spec)