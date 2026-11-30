"""Robustness (stability) check on the DEV split: perturb each image and see how often the verdict moves.

  python scripts/eval_robustness.py --category screw_bag --weights models/screw_bag_A_s42_best.pt --imgsz 640 --limit 20

This measures how stable PASS/REVIEW/FAIL is under lighting, blur, noise, rotation and occlusion. It does
not measure accuracy, and nothing here may be quoted as performance: the FINAL split stays sealed until ST-10."""
import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.core.image_io import load_image  # noqa: E402
from app.datasets.loco import DatasetLayoutError, index_category  # noqa: E402
from app.datasets.testsplit import load_split  # noqa: E402
from app.evaluation.counts import suppress_cross_class  # noqa: E402
from app.evaluation.perturb import PERTURBATIONS, select  # noqa: E402
from app.evaluation.robustness import MOVES, evaluate, silent_passes, summarize  # noqa: E402
from app.schemas.spec import load_spec  # noqa: E402
from app.services.detection.yolo_detector import YoloDetector  # noqa: E402
from app.services.verification.engine import verify_product  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", default="screw_bag", choices=["screw_bag", "splicing_connectors"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--split", default="dev", choices=["dev"], help="the FINAL split is sealed until ST-10")
    ap.add_argument("--only", nargs="+", default=None, metavar="FAMILY",
                    help=f"perturbation families to run (default all): {', '.join(PERTURBATIONS)}")
    ap.add_argument("--limit", type=int, default=None, help="use at most this many DEV images (every k-th, spread evenly)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spec", default=None, help="default: configs/products/<category>.yaml")
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--root", default="data/raw/mvtec_loco")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    suppress = args.category == "screw_bag"
    try:
        perturbations = select(args.only)
        spec = load_spec(args.spec or f"configs/products/{args.category}.yaml")
        if (args.category == "splicing_connectors") != (spec.splicing is not None):
            raise ValueError(f"spec {spec.product!r} does not match category {args.category!r}")
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be 1 or more")
        split = load_split(args.split_file or f"data/splits/test_split_{args.category}.json")
        dev = sorted(r for r, part in split["assignment"].items() if part == args.split)
        samples = {s.rel_path: s for s in index_category(args.root, args.category)}
        missing = [r for r in dev if r not in samples]
        if missing:
            raise ValueError(f"{len(missing)} split image(s) not found in the dataset: {missing[:3]}")
        if args.limit and args.limit < len(dev):
            step = len(dev) / args.limit
            dev = [dev[int(i * step)] for i in range(args.limit)]
        detector = YoloDetector(args.weights, args.imgsz, min_conf=min(0.10, spec.min_review_conf), device=args.device)
        if args.category == "screw_bag" and "screw" in detector.class_names:
            raise ValueError("this is the merged one-class screw detector; use the two-class (A) weights")

        def verdict_fn(bgr):
            dets = detector.detect(bgr)
            if suppress:
                dets = suppress_cross_class(dets)
            status, findings = verify_product(dets, spec, bgr)
            return status.value, sorted({f"{f.code}:{f.class_name}" for f in findings})

        images = ((r, split["groups"][r], split["strata"][r], load_image(samples[r].image_path).bgr) for r in dev)
        records = evaluate(images, verdict_fn, perturbations, seed=args.seed)
    except (DatasetLayoutError, ValueError, OSError, ImportError, KeyError, yaml.YAMLError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    summary = summarize(records)
    n_images = len({r["image"] for r in records})
    print(f"\n{args.category}  {args.split.upper()}: {n_images} images x {len(perturbations)} perturbations")
    print(f"detector: {detector.name}; spec: {spec.product} v{spec.version}; seed {args.seed}")
    print("STABILITY only: how often the verdict moves. Not accuracy; not quotable as performance.\n")
    head = f"{'perturbation':<20}{'n':>5}{'same':>7}{'to_flag':>9}{'to_pass':>9}{'->FAIL':>8}{'->REVIEW':>10}"
    print(head)
    for label, entry in summary.items():
        a = entry["all"]
        print(f"{label:<20}{a['n']:>5}{a['same']:>7}{a['to_flag']:>9}{a['to_pass']:>9}{a['escalated']:>8}{a['relaxed']:>10}")
    normal_flips = sum(e["normal"]["to_flag"] for e in summary.values())
    normal_n = sum(e["normal"]["n"] for e in summary.values())
    print(f"\nnormal images pushed from PASS to a flag: {normal_flips} of {normal_n} perturbed runs")
    hidden = silent_passes(records)
    print(f"defect images pushed from a flag to PASS: {len(hidden)} (each one is a defect a person would no longer see)")
    for r in hidden[:10]:
        print(f"   {r['stratum']:<28}{r['perturbation']:<20}{r['image']}")

    out = Path("reports")
    out.mkdir(exist_ok=True)
    stem = f"robustness_{args.category}_{Path(args.weights).stem}"
    (out / f"{stem}.json").write_text(json.dumps({
        "category": args.category, "detector": detector.name, "spec_version": spec.version, "split": args.split,
        "seed": args.seed, "n_images": n_images, "perturbations": [p[1] for p in perturbations],
        "summary": summary, "silent_passes": hidden, "records": records}, indent=1), encoding="utf-8")
    with (out / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "group", "stratum", "perturbation", "baseline", "verdict", "move"])
        w.writerows([[r["image"], r["group"], r["stratum"], r["perturbation"], r["baseline"], r["verdict"], r["move"]]
                     for r in records])
    print(f"\nwrote reports/{stem}.json and .csv  (moves: {', '.join(MOVES)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())