# Live workspace vision (Step 03)

Real-time Color Block detection with the existing LAB detector. No robot motion and no ROS. Status: **LOCAL_PASS on laptop (replay, mock and webcam); validation on the JetArm camera and map PENDING_HARDWARE**. No workspace config for the physical map exists yet.

## Run
```
python live_vision.py run --source 0                         # camera index (or a pipeline/device path)
python live_vision.py run --source <image|folder|video> --colors <profile> --workspace <ws.json>
python live_vision.py run --source <folder> --no-display --log output/live.jsonl   # headless replay
```
- **Display:** the overlay shows the ROI and exclusion zones, plus the bbox, centre, label and `STABLE` tag of each detection. It also shows the FPS and the source state.
- **Headless output:** a JSON summary of frames, states, detection counts and reject reasons. `--log` adds one JSON line per frame.
- **Camera ownership:** only one process may own the camera, so close `capture_dataset.py` first.

## Source states (`vision/live.py`)
| State | Meaning | Effect |
|---|---|---|
| `OK` | fresh frame | detect |
| `STALE` | a read failed, a camera frame stayed identical for more than `--stale-s`, or a read blocked longer than `--stale-s` | no targets; stability reset |
| `DISCONNECTED` | camera not opened, or `--fail-limit` failures in a row | stop; sticky, no auto-reconnect (operator restarts) |
| `ENDED` | video or folder finished | stop |

An image source repeats as a replay. A video or folder is read once.

## Workspace / ROI (`vision/workspace.py`)
`config/workspace_<id>.json` has these fields:
- `frame_size`
- `roi`: the recognition polygon
- `exclude`: named polygons for the marker, base, drop zones, tags and stacking area
- `meta`: workspace_id, status, map_id, camera_pose_id, source_frame

All coordinates are pixels of the original frame. A frame of a different size is refused, never rescaled. Saving copies the old file to `.bak-<time>`.

The detector receives the ROI minus the exclusions as a mask. Anything outside it is ignored, and an object touching its edge (partial, or overlapping the marker) is rejected as `roi_edge`. Printed map colors therefore only become candidates if they lie inside the ROI. A test on a synthetic map checks this: printed tiles and a colored marker print give zero detections, and the same frame without a workspace does give detections.

Drawing the config: `python live_vision.py roi --frame <empty-map frame> --out config/workspace_<id>.json --workspace-id ... --map-id ... --pose-id ...`. Click points, press N to close a polygon (the first is the ROI, the rest are exclusions), then S to save. Rename `exclude_N` in the JSON. The status starts as `DRAWN_UNVERIFIED`.

## Stability and the detection record
- A detection is `stable` when the same label stays within `--max-dist` px for `--min-hits` consecutive OK frames. One miss, a jump or a label change starts a new track.
- Each detection carries `frame_id`, `timestamp`, `detector=lab_color`, `class_id` (color_red/green/blue), `bbox`, `center_px` and `track_id`.
- `valid` is always `False` with `reason=not_calibrated` until the pixel-to-robot calibration of Step 07. Nothing here is a pick command.

## PENDING_HARDWARE
- Empty-map frame from the observation pose, then the ROI and exclusion polygons drawn on it, verified by the owner.
- Live preview with the JetArm camera: an empty map must give no target. Also check printed tiles and the marker, edge and partial objects, normal and dim light, and an unplugged camera giving DISCONNECTED.
- A JetArm-calibrated LAB profile (Step 02). Measure the actual FPS on the Jetson Nano.

## Step 06: one automatic mode (color + Waste Card)
`live_vision.py run` now runs LAB Color Blocks and the classical Waste Card matcher together by
default (needs the local reference sheet, see `docs/waste_recognition.md`); `--color-only` is for
debugging only.
- Fusion (`vision.live.fuse`): a color blob overlapping an accepted card (bbox overlap > 0.5 of the
  smaller box) is `duplicate_of_card`; overlapping a card that was found but not identified
  (unknown/ambiguous/partial/roi_edge) is `card_unreadable`; overlapping accepted cards keep the one
  with more inliers (`duplicate`). A class without a drop zone in `config/waste_items.json` is
  `no_drop_zone`.
- Each detection: detector, label, class_id, drop_zone, bbox, center_px, track_id, stable,
  `valid=False` (`not_calibrated`).
- `select_target`: one stable target per cycle; keeps the previous track while stable, else the
  smallest (y, x) center. Provisional order (vision only) until Step 07/08.
- Limit: a card with no geometric candidate at all (ORB finds nothing) cannot suppress a color blob
  on its print; such a blob still has to pass the shape filters. Needs real mixed/negative data.
