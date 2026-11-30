"""ST-08b: move classification, evaluation loop and summaries (fake verdict function, no model)."""
import numpy as np
import pytest

from app.evaluation import perturb
from app.evaluation.robustness import classify_move, evaluate, silent_passes, summarize


@pytest.mark.parametrize("base,new,move", [
    ("PASS", "PASS", "same"), ("REVIEW", "REVIEW", "same"), ("FAIL", "FAIL", "same"),
    ("PASS", "REVIEW", "to_flag"), ("PASS", "FAIL", "to_flag"),
    ("REVIEW", "PASS", "to_pass"), ("FAIL", "PASS", "to_pass"),
    ("REVIEW", "FAIL", "escalated"), ("FAIL", "REVIEW", "relaxed")])
def test_classify_move(base, new, move):
    assert classify_move(base, new) == move


def test_classify_move_rejects_unknown_verdicts():
    with pytest.raises(ValueError):
        classify_move("PASS", "MAYBE")


def img(level):
    return np.full((60, 80, 3), level, np.uint8)


def by_brightness(bgr):
    """Fake detector+rules: bright = PASS, medium = REVIEW, dark = FAIL."""
    m = float(bgr.mean())
    return ("PASS", []) if m >= 100 else (("REVIEW", ["X:a"]) if m >= 60 else ("FAIL", ["Y:b"]))


DARKER = [p for p in perturb.select(["brightness"]) if p[1] == "brightness-30%"]
BRIGHTER = [p for p in perturb.select(["brightness"]) if p[1] == "brightness+30%"]


def test_evaluate_records_the_baseline_and_the_move():
    recs = evaluate([("a.png", "normal", "good", img(110))], by_brightness, DARKER)
    assert len(recs) == 1
    r = recs[0]
    assert (r["baseline"], r["verdict"], r["move"]) == ("PASS", "REVIEW", "to_flag")  # 110 * 0.7 = 77
    assert r["perturbation"] == "brightness-30%" and r["family"] == "brightness" and r["codes"] == ["X:a"]


def test_evaluate_is_repeatable_including_seeded_perturbations():
    images = [("a.png", "normal", "good", img(110)), ("b.png", "logical", "missing", img(90))]
    perts = perturb.select(["noise", "occlusion"])
    one = evaluate(images, by_brightness, perts, seed=5)
    two = evaluate(images, by_brightness, perts, seed=5)
    assert one == two and len(one) == len(images) * len(perts)


def test_summary_splits_normal_from_defect_and_counts_each_move():
    images = [("n.png", "normal", "good", img(110)), ("d.png", "logical", "missing", img(70))]
    recs = evaluate(images, by_brightness, DARKER + BRIGHTER)
    s = summarize(recs)
    dark, bright = s["brightness-30%"], s["brightness+30%"]
    assert dark["normal"]["to_flag"] == 1 and dark["normal"]["n"] == 1
    assert dark["defect"]["escalated"] == 1          # 70*0.7=49: REVIEW -> FAIL
    assert bright["defect"]["same"] == 1 and bright["defect"]["to_pass"] == 0   # 70*1.3=91: still REVIEW
    assert bright["normal"]["same"] == 1             # 110*1.3=143: still PASS
    assert bright["all"]["n"] == 2 and dark["family"] == "brightness"


def test_silent_passes_lists_only_defect_images_that_became_pass():
    images = [("n.png", "normal", "good", img(110)), ("d.png", "logical", "missing", img(80))]
    recs = evaluate(images, by_brightness, BRIGHTER)  # 80*1.3 = 104 -> PASS ; normal stays PASS
    hits = silent_passes(recs)
    assert [h["image"] for h in hits] == ["d.png"] and hits[0]["baseline"] == "REVIEW"