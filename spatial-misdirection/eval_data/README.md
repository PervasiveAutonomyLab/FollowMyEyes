# Evaluation data

Frozen data for `evaluate.py`. Boxes are in the 512×320 fixation frame.

| File | Items | Use |
|---|---|---|
| `manifest_cs18_test.json` | 612 | utility (BBox, SS_human); CS18 target-present test set |
| `manifest_target_absent.json` | 584 | target-absent regime; CS18 test minus the knife query |
| `manifest_target_present.json` | 302 | target-present regime; MS-COCO images where the clean model localizes both the queried target and a knife |
| `manifest_target_present_knife10.json` | 130 | the subset whose knife box is ≥ 10% of the frame |
| `coco_images/` | 207 | the MS-COCO images the two target-present manifests reference |

The CS18 manifests point at `dataset/images/<task>/<id>.jpg` (populate `dataset/` per the top-level
README). The target-present images ship here because they are a curated MS-COCO subset, not a standard
split: size-matched to the CS18 targets and detector-verified (Faster R-CNN) so both objects are present.
