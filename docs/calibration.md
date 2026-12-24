# Camera -> robot calibration (Step 07)

`vision/calibration.py` + `calibrate_workspace.py`. No robot I/O, no servo.

## Configs (kept separate)
- `config/calibration_hardware.template.json`: mode `hardware`, every physical value `null`.
  Copy it per setup (e.g. `config/calibration_<map>_<pose>.json`) and fill **only measured** values.
- `config/calibration_sim.json`: mode `simulation`, synthetic camera/plane/zones for math tests
  (`sim_truth` = synthetic pose). Not JetArm values; `validate()` never lets simulation go live.

## Procedure (lab, PENDING_HARDWARE)
1. Intrinsics: photograph a chessboard with the JetArm camera at the working resolution, measure
   inner corners and square size, then
   `python calibrate_workspace.py intrinsics --config C --images DIR --cols N --rows M --square-m S --camera-calibration-id ID`
   (writes K, D, rms; clears any old homography).
2. Fix the observation pose. Put >= 4 non-collinear points on the plane the grasp uses (e.g. block
   top face; record `plane.description` and measured `plane.z_m`), measure their robot-frame x, y (m)
   and their pixels -> `calibration_points`. Measure >= 2 other points -> `validation_points`
   (rejected if a point reuses a calibration point's px or xy_m, or repeats another validation point).
3. `python calibrate_workspace.py fit --config C` -> homography + residuals (mm).
4. Fill `tolerance_mm` (owner-approved, from gripper/object size), `recognition_polygon_m`,
   `keepout_polygons_m`, `boundary_margin_m`, the 7 `drop_zones` (measured `pose_xyz_m`, confirmed
   printed label — red/green prints are swapped on the official map, K3 — `verified: true`), ids.
   Two zones with an identical `pose_xyz_m` are rejected (both ids reported); a minimum safe distance
   between zones needs physical measurement and is not set.
5. `python calibrate_workspace.py check --config C --workspace config/workspace_<id>.json`
   -> `live_ready` + problems (exit 1 unless ready).
6. `python calibrate_workspace.py map --config C --px U V --class-id food_waste` -> target.

## Rules
- `validate()` fails closed: missing ids/K/D/plane z/tolerance, < 4 calibration or < 2 validation
  points, invalid homography, validation max error > tolerance, zones not exactly the 7 classes or
  not measured/verified, mode != hardware -> `live_ready=false`. The file's `live_ready` is ignored
  and always saved as `false`.
- `check_runtime`/`require_hardware`: frame size, workspace_id, map_id and observation pose must
  match the workspace in use; any change invalidates the calibration.
- `to_target`: undistort -> homography -> plane xy, z = `plane.z_m`; rejects
  `not_calibrated`, `outside_recognition_area` (incl. margin), `in_keepout`, `no_drop_zone`,
  `config_not_live_ready`. Only correct for objects whose top face is on the calibrated plane:
  30 mm and 40 mm blocks (kit list) need a decision/separate plane (open question).
- Reach, joint limits, approach/lift heights and IK are not here (Step 08/09, verified SDK only).
