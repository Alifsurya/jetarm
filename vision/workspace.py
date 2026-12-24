"""Workspace config: recognition ROI + exclusion zones in original-frame pixels.

Format: {"meta": {"workspace_id", "status", "map_id", "camera_pose_id", "source_frame"},
         "frame_size": [w, h], "roi": [[x, y], ...],
         "exclude": [{"name": "marker", "polygon": [[x, y], ...]}, ...]}
Coordinates are drawn on a real empty-map frame from the observation pose; never guessed.
"""
import json
import os
import shutil
from datetime import datetime

import cv2
import numpy as np


def _check_polygon(pts, w, h, name):
    if not isinstance(pts, list) or len(pts) < 3:
        raise ValueError("%s: polygon needs >= 3 points" % name)
    for p in pts:
        if len(p) != 2 or not (0 <= p[0] < w and 0 <= p[1] < h):
            raise ValueError("%s: point %s outside frame %dx%d" % (name, p, w, h))
    if cv2.contourArea(np.asarray(pts, np.float32)) <= 0:
        raise ValueError("%s: polygon has zero area" % name)


def validate_workspace(ws):
    w, h = ws.get("frame_size", [0, 0])
    if w <= 0 or h <= 0:
        raise ValueError("frame_size must be [w, h] > 0")
    _check_polygon(ws.get("roi"), w, h, "roi")
    for i, z in enumerate(ws.get("exclude", [])):
        _check_polygon(z.get("polygon"), w, h, z.get("name") or "exclude[%d]" % i)
    return True


def load_workspace(path):
    with open(path, "r", encoding="utf-8") as f:
        ws = json.load(f)
    ws.setdefault("exclude", [])
    ws.setdefault("meta", {})
    validate_workspace(ws)
    return ws


def save_workspace(path, ws):
    """Write config; an existing file is copied to <path>.bak-<time> first."""
    validate_workspace(ws)
    backup = None
    if os.path.exists(path):
        backup = "%s.bak-%s" % (path, datetime.now().strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(path, backup)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ws, f, indent=2)
    return backup


def workspace_mask(ws, shape):
    """uint8 mask (255 = recognition area) for a frame of this shape; size must match config."""
    h, w = shape[:2]
    if [w, h] != list(ws["frame_size"]):
        raise ValueError("frame %dx%d != workspace frame_size %s; re-draw ROI, do not rescale"
                         % (w, h, ws["frame_size"]))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.asarray(ws["roi"], np.int32).reshape(-1, 1, 2)], 255)
    for z in ws["exclude"]:
        cv2.fillPoly(mask, [np.asarray(z["polygon"], np.int32).reshape(-1, 1, 2)], 0)
    return mask


def draw_workspace(img, ws):
    cv2.polylines(img, [np.asarray(ws["roi"], np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 2)
    for z in ws["exclude"]:
        pts = np.asarray(z["polygon"], np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (0, 0, 0), 2)
        cv2.putText(img, z.get("name", "exclude"), tuple(int(v) for v in pts[0, 0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img
