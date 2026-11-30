"""scripts/eval_robustness.py end to end, with a fake detector and a tiny fake LOCO folder."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

from test_eval_defects_script import FakeDetector, build_category

REPO = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location("eval_robustness_script", REPO / "scripts" / "eval_robustness.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def args(tmp_path, split, *extra, category="screw_bag", imgsz="640"):
    return ["--category", category, "--weights", "w.pt", "--imgsz", imgsz, "--root", str(tmp_path / "root"),
            "--split-file", str(split), "--spec", str(REPO / f"configs/products/{category}.yaml"), *extra]


def test_run_writes_json_and_csv_and_counts_every_image_and_perturbation(tmp_path, monkeypatch, capsys):
    mod = load_script()
    monkeypatch.setattr(mod, "YoloDetector", FakeDetector)
    monkeypatch.chdir(tmp_path)
    split = build_category(tmp_path / "root", "screw_bag")
    assert mod.main(args(tmp_path, split, "--only", "brightness", "blur")) == 0
    data = json.loads((tmp_path / "reports" / "robustness_screw_bag_w.json").read_text())
    assert data["n_images"] == 2 and len(data["records"]) == 2 * 6          # 4 brightness + 2 blur levels
    # the fake detector ignores pixels, so nothing moves: a stable system must report exactly that
    assert {r["move"] for r in data["records"]} == {"same"} and data["silent_passes"] == []
    rows = list(csv.DictReader((tmp_path / "reports" / "robustness_screw_bag_w.csv").open(encoding="utf-8")))
    assert len(rows) == 12 and set(rows[0]) == {"image", "group", "stratum", "perturbation", "baseline", "verdict", "move"}
    out = capsys.readouterr().out
    assert "STABILITY only" in out and "brightness-30%" in out


def test_limit_uses_that_many_images(tmp_path, monkeypatch):
    mod = load_script()
    monkeypatch.setattr(mod, "YoloDetector", FakeDetector)
    monkeypatch.chdir(tmp_path)
    split = build_category(tmp_path / "root", "screw_bag", n_test_good=4)
    assert mod.main(args(tmp_path, split, "--only", "noise", "--limit", "2")) == 0
    assert json.loads((tmp_path / "reports" / "robustness_screw_bag_w.json").read_text())["n_images"] == 2


def test_a_verdict_that_depends_on_pixels_shows_up_as_a_move(tmp_path, monkeypatch):
    """Detector that loses its parts when the image gets dark: darker image -> verdict changes."""
    mod = load_script()

    class Dim(FakeDetector):
        def detect(self, bgr):
            return super().detect(bgr) if bgr.mean() > 80 else []

    monkeypatch.setattr(mod, "YoloDetector", Dim)
    monkeypatch.chdir(tmp_path)
    split = build_category(tmp_path / "root", "screw_bag")   # grey 100 images: 100*0.7 = 70 < 80
    assert mod.main(args(tmp_path, split, "--only", "brightness")) == 0
    recs = json.loads((tmp_path / "reports" / "robustness_screw_bag_w.json").read_text())["records"]
    darker = [r for r in recs if r["perturbation"] == "brightness-30%"]
    assert {r["baseline"] for r in darker} == {"PASS"} and {r["move"] for r in darker} == {"to_flag"}
    assert all(r["move"] == "same" for r in recs if r["perturbation"] == "brightness+30%")


def test_final_split_is_refused(tmp_path):
    mod = load_script()
    with pytest.raises(SystemExit) as e:
        mod.main(["--weights", "w.pt", "--imgsz", "640", "--split", "final"])
    assert e.value.code == 2


@pytest.mark.parametrize("extra,msg", [(["--only", "fog"], "unknown perturbation"), (["--limit", "0"], "--limit")])
def test_bad_options_are_a_clean_error(tmp_path, monkeypatch, capsys, extra, msg):
    mod = load_script()
    monkeypatch.setattr(mod, "YoloDetector", FakeDetector)
    monkeypatch.chdir(tmp_path)
    split = build_category(tmp_path / "root", "screw_bag")
    assert mod.main(args(tmp_path, split, *extra)) == 2 and msg in capsys.readouterr().err


def test_spec_category_mismatch_is_a_clean_error(tmp_path, monkeypatch, capsys):
    mod = load_script()
    monkeypatch.setattr(mod, "YoloDetector", FakeDetector)
    monkeypatch.chdir(tmp_path)
    split = build_category(tmp_path / "root", "splicing_connectors")
    argv = args(tmp_path, split, category="splicing_connectors", imgsz="960")
    argv[argv.index("--spec") + 1] = str(REPO / "configs/products/screw_bag.yaml")
    assert mod.main(argv) == 2 and "does not match category" in capsys.readouterr().err