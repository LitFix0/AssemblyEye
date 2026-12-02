# ST-08: Robustness, human review and known limitations

Status: ST-08a (review workflow), ST-08b (perturbation harness) and ST-08c (this report) are built.
**The ST-08 acceptance criterion "evaluated on data not used for training or threshold tuning" is NOT met here.**
It is deferred to ST-10 (see "What this report does not show").

## 1. Scope and data rules

- Everything below uses the **DEV** split, which the thresholds were tuned on. The FINAL split is still sealed.
- The harness measures **stability** (how often PASS/REVIEW/FAIL moves when the image is perturbed). It never
  knows whether a verdict was right. None of these numbers is accuracy, and none may be quoted as performance.
- Sample: 20 DEV images per product, spread evenly across the split, seed 0, one run. For screw_bag that is
  7 normal images; for splicing_connectors, 8. Counts are descriptive, not rates with error bars.

## 2. What was built

| Part | What it does |
|---|---|
| ST-08a review path | A REVIEW inspection can get a reviewer decision (`confirm_pass` / `confirm_fail` / `unsure`), a name and a note. Stored in its own `reviews` table; the inspection's status is never changed; several reviews are kept (newest shown); PASS and FAIL inspections cannot be reviewed (409). History has a "Reviewed" filter and a Review column. |
| ST-08b harness | `scripts/eval_robustness.py` applies 16 perturbations (brightness +-15/30%, contrast x0.7/x1.3, blur k=5/9, noise sigma 5/15, rotation +-2/+-5 deg, occlusion 5/10%) and re-runs detector + rules. `scripts/explain_robustness.py` shows which finding codes appear or vanish. |
| ST-08c rule change | `NO_DETECTIONS`: if no box reaches the review threshold, the result is one REVIEW finding, not a pile of confident MISSING failures. |

Reproduce:

```powershell
python scripts\eval_robustness.py --category screw_bag --weights models\screw_bag_A_s42_best.pt --imgsz 640 --limit 20
python scripts\eval_robustness.py --category splicing_connectors --weights models\splicing_v2_best.pt --imgsz 960 --limit 20
python scripts\explain_robustness.py reports\robustness_<category>_<weights>.json --family rotation
```

## 3. Results (DEV, 20 images, seed 0)

Columns: same = verdict unchanged; to_flag = PASS became REVIEW/FAIL; to_pass = REVIEW/FAIL became PASS;
->FAIL = REVIEW became FAIL; ->REVIEW = FAIL became REVIEW.

### screw_bag (screw_bag_A_s42_best.pt, spec v0.2-st04)

| perturbation | same | to_flag | to_pass | ->FAIL | ->REVIEW |
|---|---:|---:|---:|---:|---:|
| brightness -30% | 17 | 0 | 2 | 0 | 1 |
| brightness -15% | 20 | 0 | 0 | 0 | 0 |
| brightness +15% | 20 | 0 | 0 | 0 | 0 |
| brightness +30% | 18 | 1 | 0 | 0 | 1 |
| contrast x0.7 | 18 | 0 | 2 | 0 | 0 |
| contrast x1.3 | 19 | 1 | 0 | 0 | 0 |
| blur k=5 | 16 | 1 | 1 | 1 | 1 |
| blur k=9 | 14 | 2 | 2 | 1 | 1 |
| noise sigma=5 | 20 | 0 | 0 | 0 | 0 |
| noise sigma=15 | 6 | 9 | 0 | 5 | 0 |
| rotate -5 deg | 19 | 0 | 0 | 0 | 1 |
| rotate -2 deg | 19 | 0 | 0 | 0 | 1 |
| rotate +2 deg | 18 | 0 | 1 | 0 | 1 |
| rotate +5 deg | 15 | 2 | 2 | 0 | 1 |
| occlude 5% | 16 | 2 | 0 | 2 | 0 |
| occlude 10% | 13 | 4 | 0 | 3 | 0 |

Normal images pushed from PASS to a flag: 15 of 112 perturbed runs. Flag -> PASS events: 10, from 3 images.

### splicing_connectors (splicing_v2_best.pt, spec v0.2-st04)

| perturbation | same | to_flag | to_pass | ->FAIL | ->REVIEW |
|---|---:|---:|---:|---:|---:|
| brightness -30% | 20 | 0 | 0 | 0 | 0 |
| brightness -15% | 20 | 0 | 0 | 0 | 0 |
| brightness +15% | 19 | 1 | 0 | 0 | 0 |
| brightness +30% | 19 | 1 | 0 | 0 | 0 |
| contrast x0.7 | 20 | 0 | 0 | 0 | 0 |
| contrast x1.3 | 19 | 1 | 0 | 0 | 0 |
| blur k=5 | 20 | 0 | 0 | 0 | 0 |
| blur k=9 | 20 | 0 | 0 | 0 | 0 |
| noise sigma=5 | 20 | 0 | 0 | 0 | 0 |
| noise sigma=15 | 16 | 3 | 0 | 1 | 0 |
| rotate -5 deg | 4 | 14 | 0 | 1 | 1 |
| rotate -2 deg | 19 | 1 | 0 | 0 | 0 |
| rotate +2 deg | 17 | 2 | 0 | 1 | 0 |
| rotate +5 deg | 6 | 12 | 0 | 1 | 1 |
| occlude 5% | 13 | 5 | 0 | 2 | 0 |
| occlude 10% | 7 | 11 | 0 | 2 | 0 |

Normal images pushed from PASS to a flag: 30 of 128 perturbed runs. Flag -> PASS events: 0.

## 4. Findings

1. **Lighting, contrast and blur are mostly benign.** Splicing moved by at most 1 image of 20 for any lighting or
   contrast level and none for blur. screw_bag moved by 0-3 for lighting and contrast, and 4-6 for blur
   (k=9: 14 of 20 unchanged).
2. **Noise sigma=15 is out of envelope for both products.** screw_bag: 14 of 20 verdicts moved (9 PASS->flag,
   5 REVIEW->FAIL); splicing: 4 of 20. Sigma=5 changed nothing. On screw_bag the new findings are
   `MISSING:washer` (13) with `EXTRA:nut` (12): a washer read as a nut.
3. **Rotation breaks splicing, and the cause is the detector, not the rules.** At +-5 deg, 16 (-5) and 14 (+5)
   of 20 verdicts moved; at +-2 deg, 1 and 3. The findings that appear are `UNCERTAIN_EXTRA:connector` (24),
   `EXTRA:cable` (7), `EXTRA:connector` (4), `DUPLICATE_DETECTION` (1) and `CABLE_TOO_SHORT` (1): extra boxes
   on tilted parts. Both models were trained with `degrees: 0.0` (see `reports/training/*/args.yaml`), so they
   have never seen a tilted part. Most moves are `UNCERTAIN_EXTRA`, which is a REVIEW (the safe direction); the
   11 confident `EXTRA` findings are FAILs and would be false rejections on a rotated normal.
   screw_bag is less affected (19, 19, 18, 15 of 20 unchanged).
4. **Occlusion moves verdicts toward flags only** (no PASS appeared from occlusion in either product). A grey
   patch can hide a part, so flagging is plausibly the right response. The harness does not record whether the
   patch covered a part, so this is not scored.
5. **Flag -> PASS events (screw_bag only) come from 3 images and are not equally solid.**
   - `logical_anomalies/136` (1_additional_nut+1_missing_washer): baseline `EXTRA:nut` + `MISSING:washer`,
     which matches the labelled defect. It turns PASS under blur, -30% brightness and x0.7 contrast, because
     the detector then reads the extra nut as a washer. A real signal, but fragile.
   - `structural_anomalies/068` (contamination): baseline `UNCERTAIN_PART:screw_long`, one borderline box.
     The count rules cannot see contamination; this flag was incidental and vanishes under 5 mild perturbations.
   - `structural_anomalies/015` (bag_broken): baseline `UNCERTAIN_PART:screw_short` + `UNCERTAIN_PART:washer`,
     again incidental; vanishes at +5 deg.
6. **Option 2 does not detect structural defects.** On the full DEV split (current spec, DEV-tuned): normal 37
   images = 34 PASS / 3 REVIEW / 0 FAIL; logical 43 = 1 / 17 / 25; structural 26 = 16 / 6 / 4. Structural PASS
   counts by type: bag_broken 3 of 5, color 4 of 5, contamination 3 of 8, part_broken 6 of 8. Where structural
   images are flagged, the two cases examined (068, 015) were side effects of the count rules. This is what the
   anomaly branch (ST-09) is for.

## 5. Decisions taken

- **Adopted: `NO_DETECTIONS` (REVIEW).** Empty or all-below-threshold detections say more about the image or
  detector than about the assembly. A real partial assembly, or even one uncertain box, still gets the normal
  rules.
- **Rejected: declaring nut and washer a competing group.** Experiment, full DEV, same weights and thresholds:
  normals unchanged (34/3/0 both ways); no defect moved toward PASS; but 9 images dropped from FAIL to REVIEW
  (all 8 nut<->washer swap defects and one `color` image). Under noise sigma=15 (20 images) it left 9 of 20
  verdicts flagged, like the current spec (same 8 vs 6; ->FAIL 2 vs 5; ->REVIEW 1 vs 0) and all 7 normals still
  flagged. Cost on clean data, no real gain under noise: not adopted. Spec file kept for reference:
  `configs/products/screw_bag_nutwasher.yaml` (experiment only).
- **No rule change for rotation.** The cause is the detector; the real fix is retraining with rotation
  augmentation, which changes the model and invalidates the DEV tuning. Recorded as an option, not done.

## 6. Operating envelope (provisional)

From a 20-image DEV sample, one seed. Not a guarantee.

| Condition | Observed |
|---|---|
| Lighting +-30%, contrast x0.7-1.3 | verdicts rarely move (see section 3) |
| Blur up to k=9 | splicing unaffected; screw_bag moves 6 of 20 at k=9 |
| Noise | sigma=5 no effect; sigma=15 not supported |
| Rotation | splicing about +-2 deg only (17-19 of 20 unchanged); +-5 deg not supported. screw_bag tolerates +-5 deg better |
| Occlusion | any occlusion raises flags; flags are the intended outcome |

## 7. Known limitations

- Stability only, DEV only, small sample, single seed. No accuracy claim.
- Splicing and screw_bag detectors were trained without rotation augmentation.
- Noise sigma=15 flags every normal screw_bag image in the sample.
- Nut/washer discrimination is the detector's weakest call; count rules cannot tell a swap from a misread.
- Structural defects (contamination, broken bag, broken part, colour) are essentially invisible to Option 2.
- `wrong_cable_location` (splicing): 6 of 8 DEV images PASS; there is no rule for it.
- Two normals at cable confidence 0.38-0.39 are REVIEW (cable accept threshold left alone pending an independent sweep).
- The weak-duplicate rule could hide a real second cable lying on top of the first.
- The API has no authentication; do not expose it. Reviewer names are free text.
- There is no export of reviewer opinions yet. When added, they stay opinions and are not treated as labels
  without a separate verification step.

## 8. What this report does not show

False-reject and missed-defect rates on data not used for tuning. Those are measured once, on FINAL, in ST-10
(and compared against the anomaly-augmented system). Until then the numbers here describe behaviour under
perturbation on tuned data and nothing more.