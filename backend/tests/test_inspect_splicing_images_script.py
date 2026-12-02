"""inspect_splicing_images.py with a fake detector and a tiny fake LOCO folder (plumbing only)."""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

from app.schemas.inspection import BBox, Detection

REPO = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location("inspect_script", REPO / "scripts" / "inspect_splicing_images.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def png(path, bgr):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), bgr)


class Fake:
    class_names = ["connector_2", "connector_3", "connector_5", "cable"]
    name = "fake"

    def __init__(self, *a, **k):
        pass

    def detect(self, bgr):
        d = lambda c, conf, b: Detection(class_name=c, confidence=conf, bbox=BBox(x1=b[0], y1=b[1], x2=b[2], y2=b[3]))
        return [d("connector_2", 0.9, (10, 60, 70, 140)), d("connector_2", 0.9, (230, 60, 290, 140)),
                d("cable", 0.5, (65, 90, 235, 110)),
                d("cable", 0.27, (80, 92, 200, 108))]  # a second, smaller, low-confidence box inside the first


def build(tmp_path):
    root = tmp_path / "root" / "splicing_connectors"
    png(root / "train" / "good" / "000.png", np.full((200, 300, 3), 100, np.uint8))
    img = np.full((200, 300, 3), 110, np.uint8)
    cv2.line(img, (65, 100), (235, 100), (0, 230, 240), 16)
    png(root / "test" / "good" / "000.png", img)
    report = {"category": "splicing_connectors", "split": "dev", "rows": [
        {"image": "test/good/000.png", "group": "normal", "stratum": "good", "verdict": "REVIEW",
         "findings": ["UNCERTAIN_EXTRA:cable"], "messages": []}]}
    rp = tmp_path / "report.json"
    rp.write_text(json.dumps(report))
    return rp


def test_dumps_boxes_and_extra_cable_relation(tmp_path, monkeypatch, capsys):
    mod = load_script()
    monkeypatch.setattr(mod, "YoloDetector", Fake)
    rp = build(tmp_path)
    rc = mod.main(["--report", str(rp), "--weights", "w.pt", "--imgsz", "960",
                   "--root", str(tmp_path / "root"), "--select", "normal-review",
                   "--spec", str(REPO / "configs/products/splicing_connectors.yaml")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "test/good/000.png" in out and "cable" in out and "uncertain" in out
    assert "overlap-of-smaller 1.00" in out  # the second box lies entirely inside the first
    assert "colour yellow" in out and "gaps to connectors" in out


def test_overlap_of_smaller_and_selection():
    mod = load_script()
    a, b = BBox(x1=0, y1=0, x2=10, y2=10), BBox(x1=2, y1=2, x2=6, y2=6)
    assert mod.overlap_of_smaller(a, b) == 1.0
    assert mod.overlap_of_smaller(a, BBox(x1=20, y1=20, x2=30, y2=30)) == 0.0
    rows = [{"group": "normal", "verdict": "PASS", "findings": []},
            {"group": "normal", "verdict": "REVIEW", "findings": ["UNCERTAIN_EXTRA:cable"]},
            {"group": "logical", "verdict": "PASS", "findings": []},
            {"group": "logical", "verdict": "REVIEW", "findings": ["UNCERTAIN_PART:cable"]},
            {"group": "logical", "verdict": "FAIL", "findings": ["MISSING:cable"]}]
    assert len(mod.select_rows(rows, "normal-review")) == 1
    assert len(mod.select_rows(rows, "defect-pass")) == 1
    assert len(mod.select_rows(rows, "defect-noise")) == 1
    assert len(mod.select_rows(rows, "all")) == 3


def test_wrong_report_is_a_clean_error(tmp_path, monkeypatch, capsys):
    mod = load_script()
    monkeypatch.setattr(mod, "YoloDetector", Fake)
    rp = tmp_path / "r.json"
    rp.write_text(json.dumps({"category": "screw_bag", "split": "dev", "rows": []}))
    rc = mod.main(["--report", str(rp), "--weights", "w.pt", "--imgsz", "960", "--root", str(tmp_path),
                   "--spec", str(REPO / "configs/products/splicing_connectors.yaml")])
    assert rc == 2 and "must be a splicing_connectors DEV report" in capsys.readouterr().err