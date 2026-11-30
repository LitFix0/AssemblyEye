"""How much does the verdict move when the image is perturbed? (ST-08b)

This measures STABILITY, not accuracy. Nothing here knows whether a verdict was right. A verdict that
changes under a mild perturbation is a weak spot worth knowing about, whether or not the baseline verdict
was correct. The two moves that matter most:
  to_flag : PASS became REVIEW/FAIL. On a normal image this is a false alarm caused by the perturbation.
  to_pass : REVIEW/FAIL became PASS. On a defect image this is a defect hidden by the perturbation: the
            dangerous direction, because nobody looks at a PASS.
"""
from collections import defaultdict
from collections.abc import Callable, Iterable

import numpy as np

from app.evaluation.perturb import Perturbation

MOVES = ("same", "to_flag", "to_pass", "escalated", "relaxed")


def classify_move(baseline: str, perturbed: str) -> str:
    for v in (baseline, perturbed):
        if v not in ("PASS", "REVIEW", "FAIL"):
            raise ValueError(f"unknown verdict {v!r}")
    if baseline == perturbed:
        return "same"
    if baseline == "PASS":
        return "to_flag"
    if perturbed == "PASS":
        return "to_pass"
    return "escalated" if perturbed == "FAIL" else "relaxed"  # REVIEW->FAIL / FAIL->REVIEW


def evaluate(images: Iterable[tuple[str, str, str, np.ndarray]],
             verdict_fn: Callable[[np.ndarray], tuple[str, list[str]]],
             perturbations: list[tuple[str, str, Perturbation]], seed: int = 0) -> list[dict]:
    """images: (name, group, stratum, bgr). verdict_fn(bgr) -> (verdict, finding codes).
    Returns one record per (image, perturbation). Each record carries the baseline verdict so it stands
    alone. Seeds are derived from the image's position, so a run repeats exactly."""
    records: list[dict] = []
    for i, (name, group, stratum, bgr) in enumerate(images):
        base, base_codes = verdict_fn(bgr)
        for family, label, fn in perturbations:
            verdict, codes = verdict_fn(fn(bgr, seed * 100_003 + i))
            records.append({"image": name, "group": group, "stratum": stratum, "family": family,
                            "perturbation": label, "baseline": base, "verdict": verdict,
                            "move": classify_move(base, verdict),
                            "baseline_codes": base_codes, "codes": codes})
    return records


def _blank() -> dict:
    return {"n": 0, **{m: 0 for m in MOVES}}


def summarize(records: list[dict]) -> dict:
    """Per perturbation label: counts of each move, overall and split into normal vs defect images."""
    out: dict[str, dict] = defaultdict(lambda: {"family": "", "all": _blank(), "normal": _blank(), "defect": _blank()})
    for r in records:
        entry = out[r["perturbation"]]
        entry["family"] = r["family"]
        for part in ("all", "normal" if r["group"] == "normal" else "defect"):
            entry[part]["n"] += 1
            entry[part][r["move"]] += 1
    return dict(out)


def silent_passes(records: list[dict]) -> list[dict]:
    """Defect images whose non-PASS baseline became PASS under a perturbation. Each one needs a look."""
    return [r for r in records if r["group"] != "normal" and r["move"] == "to_pass"]