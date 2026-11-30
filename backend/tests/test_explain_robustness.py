"""scripts/explain_robustness.py: which findings appear or vanish when a verdict moves."""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load():
    spec = importlib.util.spec_from_file_location("explain_robustness", REPO / "scripts" / "explain_robustness.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rec(image, family, label, base, verdict, base_codes, codes, move, group="normal", stratum="good"):
    return {"image": image, "group": group, "stratum": stratum, "family": family, "perturbation": label,
            "baseline": base, "verdict": verdict, "move": move, "baseline_codes": base_codes, "codes": codes}


RECORDS = [
    rec("a.png", "rotation", "rotate +5 deg", "PASS", "FAIL", [], ["CABLE_NOT_CONNECTED:cable"], "to_flag"),
    rec("b.png", "rotation", "rotate +5 deg", "PASS", "FAIL", [], ["CABLE_NOT_CONNECTED:cable", "CABLE_MISPLACED:cable"], "to_flag"),
    rec("c.png", "rotation", "rotate +5 deg", "PASS", "PASS", [], [], "same"),
    rec("d.png", "blur", "blur k=9", "REVIEW", "PASS", ["UNCERTAIN_PART:nut"], [], "to_pass", "structural", "contamination"),
]


def test_appeared_and_vanished_findings_are_counted_per_family(capsys):
    text = "\n".join(load().explain(RECORDS))
    assert "rotation: 2 moved" in text and "to_flag 2" in text
    assert "CABLE_NOT_CONNECTED:cable" in text and "CABLE_MISPLACED:cable" in text
    assert "blur: 1 moved" in text and "UNCERTAIN_PART:nut" in text
    assert "d.png  [contamination]  blur k=9: UNCERTAIN_PART:nut  ->  -" in text     # flag -> PASS listing
    assert "c.png" not in text                                                       # unmoved runs are left out


def test_filters_and_the_empty_case():
    mod = load()
    assert "d.png" not in "\n".join(mod.explain(RECORDS, family="rotation"))
    assert "CABLE" not in "\n".join(mod.explain(RECORDS, image="d.png"))
    assert mod.explain(RECORDS, image="nope") == ["no moved verdicts match"]


def test_cli_reads_a_report_and_rejects_a_bad_one(tmp_path, capsys):
    mod = load()
    good = tmp_path / "r.json"
    good.write_text(json.dumps({"category": "splicing_connectors", "detector": "fake", "seed": 0, "n_images": 4,
                                "records": RECORDS}))
    assert mod.main([str(good)]) == 0 and "CABLE_NOT_CONNECTED:cable" in capsys.readouterr().out
    assert mod.main([str(tmp_path / "missing.json")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert mod.main([str(bad)]) == 2 and "cannot read" in capsys.readouterr().err