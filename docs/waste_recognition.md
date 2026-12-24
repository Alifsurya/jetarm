# Waste Card recognition — classical OpenCV (Step 04)

`vision/waste_matcher.py` + `waste_recognition.py`. Project method (scope 24 Dec 2026); YOLOv5 not mandatory, no training.

## Pipeline
1. Templates: 12 crops from the official sheet (`config/waste_items.json`, sha256 checked), 150 px.
2. Preprocess: gray + CLAHE (lighting); NCC is gain/offset invariant.
3. ORB keypoints inside the ROI mask (`vision.workspace.workspace_mask`), ratio test per template;
   RANSAC homography only for the `top_k` templates with most matches (rotation, scale, perspective).
4. Geometry checks on the projected quad: convex, min side, side ratio, fully in frame (`partial`),
   corners inside the eroded ROI (`roi_edge`).
5. Rectify quad -> template size, NCC against all 12. Accept only if inliers >= `min_inliers`,
   NCC >= `min_ncc`, NCC margin to runner-up >= `min_margin` and ORB/NCC agree on the item.
   Else reject: `unknown`, `ambiguous`, `bad_geometry`, `partial`, `roi_edge`.
6. Output per card: `item_id`, `class_id` (category from config), `yolo_id`, `quad_px`,
   `bbox_xyxy_px`, `center_px` (projected card center), `inliers`, `ncc`, `ncc_margin`, `infer_ms`,
   `bbox_semantics=card_face`, `valid=False` (not actionable before Step 07). Up to `max_cards`.

Scores are not probabilities and not comparable with a YOLO confidence. Defaults were set on a
synthetic dev subset; re-tune on real validation before any decision (Step 05B).

## Commands
```
python waste_recognition.py run --source <image|folder> [--workspace ws.json] [--out output/waste_run]
python waste_recognition.py eval --dataset waste_dataset_synth_v1 --every 10 --offset 5 \
    --negatives dataset_jetarm/merah --negatives dataset_jetarm/hijau \
    --negatives dataset_jetarm/biru --negatives dataset_color_block/images --json output/waste_eval_test.json
python waste_recognition.py eval --dataset waste_dataset_synth_v1 --every 10 --offset 5 --exclude-item marker
```
Full synthetic evaluation (all 3,600) with per-image CSV, and unknown leave-one-out per item:
```
python waste_recognition.py eval --dataset waste_dataset_synth_v1 --every 1 --negatives ... \
    --json output/waste_eval_full3600.json --csv output/waste_eval_full3600.csv
python waste_recognition.py eval --dataset waste_dataset_synth_v1 --every 1 --only-item marker --exclude-item marker
```
`--exclude-item` drops that template; its images then count as expected `unknown`.
Dev subset used for tuning: `--offset 0`; reported test subset: `--offset 5` (disjoint rows).

## Limits
- Synthetic images use the same artwork as the templates: results are a pipeline sanity check,
  not JetArm camera accuracy. Real-camera evaluation is PENDING_HARDWARE (needs Step 01B data).
- Card-face bbox/center only; block extent and grasp point need Step 07.
- Laptop timing only; Jetson Nano latency not measured. `findHomography(maxIters=...)` and
  ORB params need a check on OpenCV 3.2.
- The matcher disables OpenCL (`cv2.ocl.setUseOpenCL(False)`) process-wide: on the laptop
  cv2 5.1 the first ORB call otherwise took ~29 s.
