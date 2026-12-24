# Real camera dataset (Step 01B)

Real JetArm camera frames, kept apart from the synthetic data of Step 01A. Status: **scripts LOCAL_PASS; camera capture and map setup PENDING_HARDWARE**. No real Waste Card frames exist yet. Never add generated or edited images to `dataset_jetarm/`.

## Layout (PRD §9.1.1)
```
dataset_jetarm/
  merah/ hijau/ biru/      # legacy color photos (kept) + new color captures
  waste/<item_id>/         # 12 folders, created on first capture
  mixed/ empty/ unknown/
  labels/<image_id>.txt    # YOLO annotations, normalized to the original frame
  manifest.csv             # one row per frame (capture_dataset.CAPTURE_FIELDS)
```
Raw frames are saved as full-resolution JPEG (quality 95) without overlay, and are never overwritten. New rows start as `qc_status=pending_review`. The owner changes it to `approved` or `rejected` after checking the frame. Legacy color photos are registered as `pending_audit`, with lighting, pose and camera `unrecorded` (54 rows: red 14, green 23, blue 17).

## Capture on the Jetson (owner/operator, robot not moving)
```
python3 capture_dataset.py --camera 0 --camera-id jetarm_cam --kind empty \
    --lighting normal --lighting-note "lampu atas nyala" --session s01_normal \
    --pose-id pose01 --map-id map_lab01 --operator <nama>
python3 capture_dataset.py ... --kind waste --label banana_peel --block-id block40_a ...
```
- The `--label` for waste must be an `item_id` from `config/waste_items.json`; for color it is `color_red`, `color_green` or `color_blue`. `mixed`, `empty` and `unknown` take no label.
- Give `--lux` if you have a lux meter. Otherwise give `--lighting-note`, describing the lamp setup consistently.
- Keep one camera pose per session. Use separate sessions for normal and dim light, and record several independent sessions per item. Do not cover the centre marker.

## Setup evidence to record (PENDING_HARDWARE)
- A full photo of the setup and an empty-map frame from the observation pose, taken before any object is placed (`--kind empty`).
- Confirmation by the owner or lab staff of the red and green colour tiles, which are printed G and R on the official map.
- Which physical cards are available and whether they match the official sheet (artwork, text, size). Also the card stock and block dimensions (mm), and the camera pose description.
- The recognition ROI and the marker keep-out. These are measured from the empty frame in Step 03, not guessed.

## Laptop preparation
```
python real_dataset.py register-legacy      # once; adds legacy rows, files untouched
python real_dataset.py status --report capture_status.json
python real_dataset.py classes              # labels/classes.txt for LabelImg (YOLO mode)
python real_dataset.py build --out waste_dataset_real_v1 --bbox-semantics card_face --annotator <nama>
```
- `status` checks that each file exists and its sha256 matches, that ids are unique, that labels, lighting and QC values are valid, and that no unregistered files are present. It reports counts per item and lighting, the sessions per item, and the shortage against the target: 25 normal + 25 dim per item, 100 per color, 200 mixed and 100 negative.
- `build` uses only `approved` waste and empty frames. A waste frame needs exactly one label of its class; an empty frame needs an empty label file. If any of these checks fails, the build writes nothing.
- `build` then letterboxes each frame to 640 and transforms its boxes. It splits whole sessions with a 60/20/20 seed and writes `splits.json`. Pass that file back with `--splits` to keep the test set frozen.
- Finally `build` runs the Step 01A validator and writes the integrity report. The output is gitignored (`waste_dataset*/`).
- `--bbox-semantics` must match how the annotations were drawn. Never mix `card_face` and `block_extent`.

## Not covered yet
- Mixed scenes need a per-object annotation table, with color ground truth and `eligible_pick`/`reject_reason` columns. `unknown` frames still need an ambiguity review.
- Both are captured and counted, but `build` does not use them.
- The color frames feed the LAB calibration in Step 02, not YOLO.
