# Waste Card recognition — classical OpenCV (Step 04)

`vision/waste_matcher.py` + `waste_recognition.py`. Project method (scope 24 Dec 2026); YOLOv5 not mandatory, no training.

## Pipeline
1. Templates: 12 crops from the official sheet (`config/waste_items.json`, sha256 checked), 150 px.
2. Preprocess: gray + CLAHE (lighting); NCC is gain/offset invariant.
3. ORB keypoints inside the ROI mask (`vision.workspace.workspace_mask`), ratio test per template. Only the largest
   group of matches that agree on the card's rotation (`angle_tol`) and centre (`center_tol`) goes on to the RANSAC
   homography (rotation, scale, perspective), for up to `top_k` templates (12 = all), in 4 threads. If no card is
   found: once more with `ratio_retry`, which then needs `retry_inliers`.
4. Geometry checks on the projected quad: convex, min side, side ratio, fully in frame (`partial`),
   corners inside the eroded ROI (`roi_edge`).
5. Rectify quad -> template size, NCC against all 12. Accept only if inliers >= `min_inliers`,
   NCC >= `min_ncc`, NCC margin to runner-up >= `min_margin` and ORB/NCC agree on the item.
   Else reject: `unknown`, `ambiguous`, `bad_geometry`, `partial`, `roi_edge`.
6. Repeat 3-5 outside the accepted cards until nothing new is found: strong cards otherwise use up the ORB features
   and hide weaker ones.
   All 3,600 synthetic images (2026-12-26): 3,599 correct, 0 wrong, 1 rejected; 0 leave-one-out accepts; laptop p50
   63 ms (one search, before 2026-12-26: 3,557 / 0 / 43, 57 ms; repeated search without step 3's grouping: 3,572, 117 ms).
7. Output per card: `item_id`, `class_id` (category from config), `yolo_id`, `quad_px`,
   `bbox_xyxy_px`, `center_px` (projected card center), `inliers`, `ncc`, `ncc_margin`, `infer_ms`,
   `bbox_semantics=card_face`, `valid=False` (not actionable before Step 07). Up to `max_cards`.

Scores are not probabilities. Defaults (min_inliers 10, min_ncc 0.30, min_margin 0.12, CLAHE)
come from `tune` on the synthetic tune split. `center_tol` 0.4 and `retry_inliers` 15 were chosen on the tune split and
development scenes (retry: true cards >= 21 inliers, false ones <= 13). Re-tune on real JetArm validation (Step 05B).

## Method choice (Step 05, synthetic, laptop)
- Splits by manifest row: tune = idx % 5 == 0 (720), eval = rest (2,880). `tune` never reads eval rows.
- `tune` sweeps preprocessing (clahe / equalize / none / clahe+800 features) and thresholds for
  ORB-only vs ORB+NCC; a config is "safe" only with 0 wrong, 0 leave-one-out unknown and 0 negative
  false accepts; picks the centre of the best safe plateau.
- Chosen: ORB + homography + rectified NCC with CLAHE. ORB-only matched recall on tune but only one
  safe grid point (thin margin); equalizeHist lost ~half the cards; no-preprocess was ~8 ms faster
  with slightly lower recall. Brute-force template matching without ORB (exploratory, 24 images,
  3 scales x 12 rotations, half resolution): 17/24 top-1, ~0.9 s/frame on the laptop: unsuitable
  for Jetson Nano and it cannot handle perspective or reject unknowns.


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
Tuning and split evaluation:
```
python waste_recognition.py tune --dataset waste_dataset_synth_v1 --negatives dataset_color_block/images --json output/waste_tune.json
python waste_recognition.py eval --dataset waste_dataset_synth_v1 --split eval --every 1 --loo \
    --negatives dataset_jetarm/merah --negatives dataset_jetarm/hijau --negatives dataset_jetarm/biru --json output/waste_eval_split_tuned.json
```
`--loo` re-runs each image without its own template (unknown test); `--params` overrides matcher params.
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
