"""ST-08c: an image where nothing usable was detected is REVIEW, never a pile of confident MISSING FAILs."""
import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.settings import load_settings
from app.main import create_app
from app.schemas.inspection import BBox, Detection, Status
from app.schemas.spec import load_spec
from app.services.verification.engine import verify_product

REPO = Path(__file__).resolve().parents[2]
SCREW = load_spec(REPO / "configs/products/screw_bag.yaml")        # accept 0.60, review 0.30
SPLICE = load_spec(REPO / "configs/products/splicing_connectors.yaml")
IMG = np.full((200, 300, 3), 100, np.uint8)


def det(cls, conf, x=10):
    return Detection(class_name=cls, confidence=conf, bbox=BBox(x1=x, y1=10, x2=x + 30, y2=50))


def test_no_boxes_at_all_is_one_review_finding():
    status, findings = verify_product([], SCREW)
    assert status == Status.REVIEW
    assert [f.code for f in findings] == ["NO_DETECTIONS"] and findings[0].status == Status.REVIEW
    assert findings[0].evidence == {"boxes_below_review_threshold": 0, "best_confidence": None}


def test_only_boxes_below_the_review_threshold_count_as_nothing_detected():
    status, findings = verify_product([det("nut", 0.20), det("washer", 0.12, 60)], SCREW)
    assert status == Status.REVIEW and [f.code for f in findings] == ["NO_DETECTIONS"]
    assert findings[0].evidence == {"boxes_below_review_threshold": 2, "best_confidence": 0.2}


def test_one_uncertain_box_is_usable_so_the_normal_rules_apply():
    status, findings = verify_product([det("nut", 0.35)], SCREW)        # 0.30 <= 0.35 < 0.60
    codes = {f.code for f in findings}
    assert "NO_DETECTIONS" not in codes and "MISSING" in codes and status == Status.FAIL


def test_a_real_partial_assembly_is_still_a_fail_not_a_review():
    status, findings = verify_product([det("screw_long", 0.9), det("nut", 0.9, 60)], SCREW)
    assert status == Status.FAIL and "NO_DETECTIONS" not in {f.code for f in findings}


def test_splicing_nothing_detected_is_review():
    status, findings = verify_product([], SPLICE, IMG)
    assert status == Status.REVIEW and [f.code for f in findings] == ["NO_DETECTIONS"]


def test_splicing_uses_the_per_class_threshold_for_usable():
    cable_review = SPLICE.thresholds_for("cable").review_conf              # cable is accepted lower than connectors
    assert cable_review < SPLICE.thresholds.review_conf
    _, findings = verify_product([det("cable", cable_review + 0.01)], SPLICE, IMG)
    assert "NO_DETECTIONS" not in {f.code for f in findings}


def test_splicing_still_requires_the_image_even_when_nothing_was_detected():
    with pytest.raises(ValueError):
        verify_product([], SPLICE, None)


def test_api_returns_review_with_the_finding_for_an_empty_detector_result(tmp_path):
    class Empty:
        name = "fake:empty"
        class_names = []

        def detect(self, bgr):
            return []

    settings = dataclasses.replace(load_settings(), data_dir=tmp_path / "img", db_path=tmp_path / "h.db")
    client = TestClient(create_app(settings, lambda e: Empty()), raise_server_exceptions=False)
    png = cv2.imencode(".png", IMG)[1].tobytes()
    r = client.post("/inspect", data={"product": "screw_bag"}, files={"file": ("a.png", png, "image/png")})
    assert r.status_code == 200
    body = r.json()["result"]
    assert body["status"] == "REVIEW" and [f["code"] for f in body["findings"]] == ["NO_DETECTIONS"]
    assert all(c["confident"] == 0 and c["uncertain"] == 0 for c in body["components"])
    assert client.get(r.json()["evidence"]["annotated_url"]).status_code == 200     # the overlay still draws