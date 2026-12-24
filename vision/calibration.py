"""Camera -> robot coordinates (Step 07): intrinsics, planar homography, validation, hardware gate.

Config (JSON, one per physical setup) keys:
  mode                "hardware" | "simulation" (simulation can never pass the hardware gate)
  calibration_id, camera_calibration_id, observation_pose_id, map_id, workspace_id, frame_size
  robot_frame_id, unit ("m")
  camera: {K 3x3, D [k1 k2 p1 p2 k3], image_size [w, h], rms_px, board}   (null until measured)
  plane: {description, z_m}      plane the correspondences were measured on (e.g. block top face)
  calibration_points / validation_points: [{"px": [u, v], "xy_m": [x, y]}, ...]  (measured)
  homography: 3x3 undistorted px -> plane xy (m), fitted by `fit`; residuals: computed
  tolerance_mm        approved by the owner from gripper/object size; no default
  recognition_polygon_m, keepout_polygons_m
  drop_zones: exactly 7 {zone_id, class_id, printed_label, pose_xyz_m, verified}
  live_ready          computed by validate(); never trusted from the file
Python 3.6 / OpenCV 3 compatible. No robot I/O here.
"""
import json
import os
import shutil
from datetime import datetime

import cv2
import numpy as np

ZONE_CLASSES = ("color_red", "color_green", "color_blue", "food_waste", "residual_waste",
                "hazardous_waste", "recyclable_waste")
REQUIRED = ("calibration_id", "camera_calibration_id", "observation_pose_id", "map_id",
            "workspace_id", "frame_size", "robot_frame_id", "tolerance_mm")


# ---------------------------------------------------------------- math
def calibrate_intrinsics(images, pattern, square_m):
    """Chessboard intrinsics. pattern = inner corners (cols, rows), square_m measured, no default.
    -> dict(K, D, image_size, rms_px, views)."""
    cols, rows = pattern
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_m)
    objs, imgs, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for img in images:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = gray.shape[::-1]
        elif gray.shape[::-1] != size:
            raise ValueError("all calibration images must have the same size")
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if ok:
            objs.append(obj)
            imgs.append(cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), crit))
    if len(objs) < 3:
        raise ValueError("chessboard found in %d images; need >= 3" % len(objs))
    rms, K, D = cv2.calibrateCamera(objs, imgs, size, None, None)[:3]
    return {"K": K.tolist(), "D": D.ravel().tolist(), "image_size": list(size),
            "rms_px": round(float(rms), 4), "views": len(objs)}


def undistort_px(px, camera):
    """Pixel points -> undistorted pixel points (same K); identity if camera has no K/D."""
    pts = np.asarray(px, np.float64).reshape(-1, 1, 2)
    if not camera or camera.get("K") is None or camera.get("D") is None:
        return pts.reshape(-1, 2)
    K = np.asarray(camera["K"], np.float64)
    return cv2.undistortPoints(pts, K, np.asarray(camera["D"], np.float64), P=K).reshape(-1, 2)


def _non_collinear(xy):
    xy = np.asarray(xy, np.float64)
    if len(xy) < 4:
        return False
    c = xy - xy.mean(axis=0)
    return np.linalg.svd(c, compute_uv=False)[-1] > 1e-6 * max(1.0, np.abs(c).max())


def fit_homography(points, camera=None):
    """>= 4 non-collinear measured pairs on one plane -> H (undistorted px -> xy m)."""
    if len(points) < 4:
        raise ValueError("need >= 4 calibration points, got %d" % len(points))
    px = undistort_px([p["px"] for p in points], camera)
    xy = np.asarray([p["xy_m"] for p in points], np.float64)
    if not _non_collinear(xy) or not _non_collinear(px):
        raise ValueError("calibration points are collinear")
    H, _ = cv2.findHomography(px, xy, 0)
    if H is None:
        raise ValueError("homography fit failed")
    return H


def px_to_plane(H, px, camera=None):
    pts = undistort_px(px, camera).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)


def residuals_mm(H, points, camera=None):
    if not points:
        return None
    est = px_to_plane(H, [p["px"] for p in points], camera)
    err = np.linalg.norm(est - np.asarray([p["xy_m"] for p in points]), axis=1) * 1000.0
    return {"n": len(points), "mean_mm": round(float(err.mean()), 3), "max_mm": round(float(err.max()), 3)}


def inside(poly, xy, margin=0.0):
    """True if xy is inside poly and at least margin (same unit) from its edge."""
    d = cv2.pointPolygonTest(np.asarray(poly, np.float32).reshape(-1, 1, 2),
                             (float(xy[0]), float(xy[1])), True)
    return d >= margin


# ---------------------------------------------------------------- config
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(path, cfg):
    """Write config; an existing file is copied to <path>.bak-<time> first. live_ready not stored."""
    cfg = dict(cfg, live_ready=False)
    backup = None
    if os.path.exists(path):
        backup = "%s.bak-%s" % (path, datetime.now().strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(path, backup)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return backup


def fit_config(cfg):
    """Fit H from calibration_points, compute residuals on calibration and validation points."""
    H = fit_homography(cfg.get("calibration_points") or [], cfg.get("camera"))
    out = dict(cfg, homography=H.tolist())
    out["residuals"] = {"calibration": residuals_mm(H, cfg["calibration_points"], cfg.get("camera")),
                        "validation": residuals_mm(H, cfg.get("validation_points") or [], cfg.get("camera"))}
    return out


def _zone_problems(zones, hardware):
    probs = []
    if not isinstance(zones, list) or len(zones) != 7:
        return ["drop_zones must have exactly 7 entries"]
    classes = [z.get("class_id") for z in zones]
    if sorted(classes) != sorted(ZONE_CLASSES):
        probs.append("drop_zones class_ids must be exactly %s" % (ZONE_CLASSES,))
    if len(set(z.get("zone_id") for z in zones)) != 7:
        probs.append("drop_zones zone_id must be unique")
    seen = []  # (zone_id, pose) of valid poses; identical targets are rejected (no distance guess)
    for z in zones:
        p = z.get("pose_xyz_m")
        if p is not None and (not isinstance(p, list) or len(p) != 3 or
                              not all(isinstance(v, (int, float)) and np.isfinite(v) for v in p)):
            probs.append("zone %s: pose_xyz_m must be [x, y, z]" % z.get("zone_id"))
        elif p is not None:
            for zid, q in seen:
                if np.allclose(p, q, rtol=0, atol=1e-9):
                    probs.append("zones %s and %s share pose_xyz_m %s" % (zid, z.get("zone_id"), p))
            seen.append((z.get("zone_id"), p))
        if hardware and (p is None or z.get("verified") is not True):
            probs.append("zone %s: pose not measured/verified" % z.get("zone_id"))
    return probs


def _same_point(a, b):
    """Same measurement if pixel or plane coordinates coincide (not independent)."""
    return any(np.allclose(np.asarray(a[k], np.float64), np.asarray(b[k], np.float64), rtol=0, atol=1e-9)
               for k in ("px", "xy_m"))


def _validation_problems(cal_pts, val_pts):
    """Validation points must not reuse fit points nor repeat; >= 2 distinct independent ones."""
    probs, n = [], 0
    for i, v in enumerate(val_pts):
        j = next((j for j, c in enumerate(cal_pts) if _same_point(v, c)), None)
        k = next((k for k in range(i) if _same_point(v, val_pts[k])), None)
        if j is not None:
            probs.append("validation point %d reuses calibration point %d" % (i, j))
        elif k is not None:
            probs.append("validation point %d duplicates validation point %d" % (i, k))
        else:
            n += 1
    if n < 2:
        probs.append("need >= 2 independent validation points")
    return probs


def validate(cfg):
    """-> (live_ready, problems). Fail closed: anything missing/unmeasured/unverified blocks."""
    probs = []
    mode = cfg.get("mode")
    if mode not in ("hardware", "simulation"):
        probs.append("mode must be hardware or simulation")
    hw = mode == "hardware"
    if not hw:
        probs.append("mode=%s: never live" % mode)
    for k in REQUIRED:
        if cfg.get(k) in (None, "", []):
            probs.append("%s missing" % k)
    cam = cfg.get("camera") or {}
    if cam.get("K") is None or cam.get("D") is None:
        probs.append("camera intrinsics K/D missing")
    elif cfg.get("frame_size") and list(cam.get("image_size") or []) != list(cfg["frame_size"]):
        probs.append("camera image_size %s != frame_size %s" % (cam.get("image_size"), cfg["frame_size"]))
    if (cfg.get("plane") or {}).get("z_m") is None:
        probs.append("plane.z_m (height of the calibrated plane) missing")
    if cfg.get("unit") != "m":
        probs.append("unit must be m")
    if len(cfg.get("calibration_points") or []) < 4:
        probs.append("need >= 4 calibration points")
    probs += _validation_problems(cfg.get("calibration_points") or [], cfg.get("validation_points") or [])
    if cfg.get("homography") is None:
        probs.append("homography not fitted")
    else:
        try:
            H = np.asarray(cfg["homography"], np.float64)
            if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-12:
                probs.append("homography invalid")
            else:
                val = residuals_mm(H, cfg.get("validation_points") or [], cam)
                tol = cfg.get("tolerance_mm")
                if val and tol is not None and val["max_mm"] > float(tol):
                    probs.append("validation max error %.2f mm > tolerance %.2f mm" % (val["max_mm"], tol))
        except (TypeError, ValueError):
            probs.append("homography invalid")
    if not cfg.get("recognition_polygon_m") or len(cfg["recognition_polygon_m"]) < 3:
        probs.append("recognition_polygon_m missing")
    probs += _zone_problems(cfg.get("drop_zones"), hw)
    return (hw and not probs), probs


def check_runtime(cfg, frame_shape, workspace_meta):
    """Calibration must belong to this frame size, workspace, map and camera pose."""
    probs = []
    h, w = frame_shape[:2]
    if list(cfg.get("frame_size") or []) != [w, h]:
        probs.append("frame %dx%d != calibration frame_size %s" % (w, h, cfg.get("frame_size")))
    meta = workspace_meta or {}
    for k_cal, k_ws in (("workspace_id", "workspace_id"), ("map_id", "map_id"),
                        ("observation_pose_id", "camera_pose_id")):
        if cfg.get(k_cal) != meta.get(k_ws):
            probs.append("%s %s != workspace %s %s" % (k_cal, cfg.get(k_cal), k_ws, meta.get(k_ws)))
    return probs


def require_hardware(cfg, frame_shape, workspace_meta):
    """Raise unless the config is a validated hardware calibration matching the runtime setup."""
    ok, probs = validate(cfg)
    probs = probs + check_runtime(cfg, frame_shape, workspace_meta)
    if not ok or probs:
        raise RuntimeError("hardware calibration not valid: " + "; ".join(probs))
    return True


def to_target(det, cfg):
    """Vision detection -> target dict in the robot plane. Never actionable unless validate() passes.

    Returns target with pose_m [x, y, z] or None and reject_reason. z = calibrated plane height:
    only correct for objects whose top face lies on that plane.
    """
    ok, probs = validate(cfg)
    zone = next((z for z in cfg.get("drop_zones") or [] if z.get("class_id") == det.get("class_id")), None)
    t = {"detection_track": det.get("track_id"), "class_id": det.get("class_id"),
         "calibration_id": cfg.get("calibration_id"), "robot_frame_id": cfg.get("robot_frame_id"),
         "drop_zone_id": zone and zone.get("zone_id"), "pose_m": None, "valid": False,
         "simulation": cfg.get("mode") != "hardware", "reject_reason": None}
    if cfg.get("homography") is None or (cfg.get("plane") or {}).get("z_m") is None:
        t["reject_reason"] = "not_calibrated"
        return t
    x, y = px_to_plane(cfg["homography"], [det["center_px"]], cfg.get("camera"))[0]
    t["pose_m"] = [round(float(x), 4), round(float(y), 4), float(cfg["plane"]["z_m"])]
    poly = cfg.get("recognition_polygon_m")
    if not poly or not inside(poly, (x, y), float(cfg.get("boundary_margin_m") or 0.0)):
        t["reject_reason"] = "outside_recognition_area"
    elif any(inside(k, (x, y)) for k in cfg.get("keepout_polygons_m") or []):
        t["reject_reason"] = "in_keepout"
    elif zone is None:
        t["reject_reason"] = "no_drop_zone"
    elif not ok:
        t["reject_reason"] = "config_not_live_ready"
    else:
        t["valid"] = True
    return t
