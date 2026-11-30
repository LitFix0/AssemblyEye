"""Explain a robustness report (from eval_robustness.py): WHICH findings appear or disappear when the verdict moves.

  python scripts/explain_robustness.py reports/robustness_splicing_connectors_splicing_v2_best.json
  python scripts/explain_robustness.py <report.json> --image 136 --family blur

Counts say how often a verdict moved; this says why, by comparing each moved run's finding codes with its
baseline's. It reads the report only: no model, no dataset."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def explain(records: list[dict], image: str | None = None, family: str | None = None, top: int = 6) -> list[str]:
    rows = [r for r in records if r["move"] != "same"
            and (image is None or image in r["image"]) and (family is None or r["family"] == family)]
    if not rows:
        return ["no moved verdicts match"]
    out: list[str] = []
    by_family: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_family[r["family"]].append(r)
    for fam, rs in by_family.items():
        moves = Counter(r["move"] for r in rs)
        out.append(f"\n{fam}: {len(rs)} moved  ({', '.join(f'{m} {n}' for m, n in moves.most_common())})")
        appeared = Counter(c for r in rs if r["move"] in ("to_flag", "escalated")
                           for c in set(r["codes"]) - set(r["baseline_codes"]))
        vanished = Counter(c for r in rs if r["move"] in ("to_pass", "relaxed")
                           for c in set(r["baseline_codes"]) - set(r["codes"]))
        if appeared:
            out.append("   findings that APPEARED (PASS->flag, REVIEW->FAIL):")
            out += [f"      {c:<46}{n:>4}" for c, n in appeared.most_common(top)]
        if vanished:
            out.append("   findings that VANISHED (flag->PASS, FAIL->REVIEW):")
            out += [f"      {c:<46}{n:>4}" for c, n in vanished.most_common(top)]
    hidden = [r for r in rows if r["move"] == "to_pass"]
    if hidden:
        out.append("\nflag -> PASS, by image (baseline findings -> findings after the perturbation):")
        for r in sorted(hidden, key=lambda r: (r["image"], r["perturbation"])):
            out.append(f"   {r['image']}  [{r['stratum']}]  {r['perturbation']}: "
                       f"{', '.join(r['baseline_codes']) or '-'}  ->  {', '.join(r['codes']) or '-'}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report")
    ap.add_argument("--image", default=None, help="only images whose path contains this text")
    ap.add_argument("--family", default=None, help="only this perturbation family")
    args = ap.parse_args(argv)
    try:
        data = json.loads(Path(args.report).read_text(encoding="utf-8"))
        records = data["records"]
    except (OSError, ValueError, KeyError) as e:
        print(f"ERROR: cannot read a robustness report from {args.report}: {e}", file=sys.stderr)
        return 2
    print(f"{data.get('category')}  {data.get('detector')}  seed {data.get('seed')}  ({data.get('n_images')} images)")
    print("\n".join(explain(records, args.image, args.family)))
    return 0


if __name__ == "__main__":
    sys.exit(main())