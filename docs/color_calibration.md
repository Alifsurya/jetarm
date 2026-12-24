# Color Block LAB calibration (Step 02)

LAB segmentation for the 3 Color Blocks; no YOLO. Status: **tooling LOCAL_PASS; JetArm camera calibration PENDING_HARDWARE**. No profile in this repo is calibrated for the JetArm camera.

## Detector (`vision/color_detector.py`)
The pipeline converts BGR to LAB, applies an `inRange` per color, runs open/close morphology, finds external contours and then applies the filters. Each detection has a `label`, `center_px` (moments), `bbox` (x, y, w, h) and `area_px2`, all in pixels. These are not robot coordinates.

- **Input:** frames must be BGR uint8. An RGB frame swaps red and blue, and a test covers this.
- **Filters:** the area range (`min_area`, `max_area`) and the shape checks. Shape covers 4–6 polygon vertices, so a cube seen from the top or at an angle passes and a circle (~8) does not. It also covers solidity, extent and aspect ratio. Defaults are in `DEFAULT_PARAMS`; these are geometric starting values, not camera calibration.
- **Optional `roi` polygon:** objects outside the polygon, or touching its edge, are rejected (`roi_edge`). The real recognition ROI and marker keep-out come in Step 03.
- **Unknown objects:** a color outside the profile yields nothing. Two colors on the same object give `ambiguous_color`. Pass `rejected=[]` to get every rejected candidate with its reason. Rejected objects are never picked.

## Profiles (`config/*.json`)
Format: `{"meta": {...}, "params": {...}, "colors": {"merah": {"lower": [L,a,b], "upper": [...], "bgr": [...]}}}`. Values are 8-bit LAB as OpenCV uses it (0–255), not raw CIELAB. The old flat format (colors only) still loads. `save_profile` copies the old file to `<file>.bak-<time>`; to roll back, copy that file back.

| Profile | Status | Use |
|---|---|---|
| `colors.json` | synthetic demo values, not calibrated | `main.py` demo, regression tests |
| `colors_public_v1.json` | `EXPLORATORY_PUBLIC_NOT_JETARM`, fitted on 12 public images (CC BY 4.0) | exploration only |

## Calibration tool (`calibrate_color.py`)
```
python calibrate_color.py sample  --images <dir> --labels <labels_dir> --color merah   # owner draws boxes (GUI)
python calibrate_color.py fit     --images <dir> --labels <labels_dir> --out config/colors_<id>.json \
       --profile-id <id> --status <STATUS> --source "<camera, light, session>"
python calibrate_color.py eval    --profile <p> --images <dir> --labels <labels_dir> --holdout-from <p>
python calibrate_color.py eval    --profile <p> --images dataset_jetarm          # image level, folder label
python calibrate_color.py preview --profile <p> --images <dir> --out output/<name>
```
- `fit` takes the per-color percentiles (default 1–99) of human-labelled pixels. Every 3rd sorted file is held out and its name stored in `meta.holdout_images`; held-out files are never used for fitting. The default class map is the public one: `0=biru,1=hijau,2=merah`.
- `eval` with `--labels` scores per object: a detection is a TP when its centre lies inside a GT polygon of the same color. Without `--labels` it scores per image: a photo passes when it has exactly one block, of its folder's color.

## Results on existing data (laptop, 2026-12-24)
| Profile | Public holdout, 6 images, TP/FP/FN | JetArm legacy photos, image level |
|---|---|---|
| `colors.json` (synthetic) | red 1/0/5, green 0/0/5, blue 0/0/12 | red 10/14, green 1/23, blue 0/17 |
| `colors_public_v1.json` | red 2/1/4, green 0/1/5, blue 11/0/1 | red 9/14, green 6/23, blue 12/17 |

- The public set mostly fails on touching cubes: merged blobs are rejected on solidity or vertex count, which is correct because no pick is allowed on them.
- On the JetArm photos, the public blue range (b ≤ 122) also matches the bluish white paper. The ranges do not transfer to this camera and light.
- The 54 legacy photos are a single cube on white paper, not the official map. Lighting and pose were not recorded (`pending_audit`).

## JetArm calibration procedure (PENDING_HARDWARE)
1. Capture sessions with `capture_dataset.py --kind color`, from the real observation pose, on the official map, in normal and dim light. Also capture empty-map frames (`--kind empty`).
2. Run `sample` on the training sessions only, drawing a box on the top face of each block. Then run `fit` with `--status JETARM_CALIBRATED_<session>` and an honest `--source`.
3. Run `eval` on other sessions, which must stay untouched. The empty map must give zero detections inside the ROI. Run `preview` and check the masks. Record the results in PROGRESS before any threshold is used for picking.
