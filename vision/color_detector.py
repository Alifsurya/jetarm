"""Deteksi balok berwarna dengan segmentasi LAB dan kontur."""
import json
import os
import shutil
from datetime import datetime

import cv2
import numpy as np

# Filter bentuk/luas. Nilai geometris awal (bukan kalibrasi kamera JetArm); dapat ditimpa profil.
DEFAULT_PARAMS = {
    "min_area": 500,       # px^2, lebih kecil dianggap noise
    "max_area": 0,         # px^2, 0 = tanpa batas
    "kernel": 3,           # morfologi open/close
    "approx_eps": 0.03,    # approxPolyDP relatif keliling
    "min_vertices": 4,     # kubus tampak atas = 4, miring = 5-6; lingkaran ~8
    "max_vertices": 6,
    "min_solidity": 0.8,   # luas / luas convex hull
    "min_extent": 0.6,     # luas / luas minAreaRect
    "max_aspect": 2.0,     # sisi panjang / pendek minAreaRect
    "max_color_overlap": 0.5,  # irisan bbox beda warna / bbox terkecil -> ambigu
}


def validate_colors(colors):
    if not colors:
        raise ValueError("profil warna kosong")
    for label, cfg in colors.items():
        lo, hi = cfg.get("lower"), cfg.get("upper")
        if not (isinstance(lo, list) and isinstance(hi, list) and len(lo) == 3 and len(hi) == 3):
            raise ValueError("%s: lower/upper harus 3 nilai LAB" % label)
        if not all(0 <= a <= b <= 255 for a, b in zip(lo, hi)):
            raise ValueError("%s: butuh 0 <= lower <= upper <= 255 (LAB 8-bit OpenCV)" % label)
    return True


def merge_params(params):
    unknown = set(params) - set(DEFAULT_PARAMS)
    if unknown:
        raise ValueError("parameter tidak dikenal: %s" % sorted(unknown))
    out = dict(DEFAULT_PARAMS)
    out.update(params)
    return out


def load_profile(path):
    """Profil = {"meta", "params", "colors"}; format lama (hanya warna) tetap diterima."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "colors" not in data:
        data = {"colors": data}
    validate_colors(data["colors"])
    return {"meta": data.get("meta", {}), "params": merge_params(data.get("params", {})),
            "colors": data["colors"]}


def save_profile(path, profile):
    """Tulis profil; file lama dicadangkan ke <path>.bak-<waktu> (rollback manual)."""
    validate_colors(profile["colors"])
    merge_params(profile.get("params", {}))
    backup = None
    if os.path.exists(path):
        backup = "%s.bak-%s" % (path, datetime.now().strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(path, backup)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    return backup


def _shape_reason(contour, area, p):
    if p["max_area"] and area > p["max_area"]:
        return "too_large"
    hull = cv2.contourArea(cv2.convexHull(contour))
    (rw, rh) = cv2.minAreaRect(contour)[1]
    if hull <= 0 or min(rw, rh) <= 0:
        return "degenerate"
    n = len(cv2.approxPolyDP(contour, p["approx_eps"] * cv2.arcLength(contour, True), True))
    if not p["min_vertices"] <= n <= p["max_vertices"]:
        return "shape_vertices"
    if area / hull < p["min_solidity"]:
        return "shape_solidity"
    if area / (rw * rh) < p["min_extent"]:
        return "shape_extent"
    if max(rw, rh) / min(rw, rh) > p["max_aspect"]:
        return "shape_aspect"
    return None


def _overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / float(min(aw * ah, bw * bh))


def detect_color_blocks(frame, colors, min_area=None, roi=None, rejected=None, **params):
    """Mengembalikan daftar objek dengan kelas, pusat piksel, luas dan bbox.

    roi: poligon [[x, y], ...] atau mask uint8 (255 = boleh); objek di luar/menyentuh tepi ditolak.
    rejected: list opsional, diisi kandidat yang ditolak beserta alasannya.
    Warna di luar profil tidak menghasilkan objek (unknown -> tidak diambil).
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Citra BGR uint8 tidak valid.")
    p = merge_params(params)
    if min_area is not None:
        p["min_area"] = min_area
    rejected = [] if rejected is None else rejected

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    k = int(p["kernel"])
    kernel = np.ones((k, k), dtype=np.uint8)
    inner = None
    if roi is not None:
        if isinstance(roi, np.ndarray) and roi.ndim == 2:  # mask: ROI minus exclusion zones
            if roi.shape != frame.shape[:2]:
                raise ValueError("ukuran mask ROI tidak sama dengan frame")
            roi_mask = roi
        else:
            roi_mask = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillPoly(roi_mask, [np.asarray(roi, np.int32).reshape(-1, 1, 2)], 255)
        inner = cv2.erode(roi_mask, np.ones((5, 5), np.uint8))
    candidates = []

    for label, config in colors.items():
        lower = np.array(config["lower"], dtype=np.uint8)
        upper = np.array(config["upper"], dtype=np.uint8)
        mask = cv2.inRange(lab, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        if roi is not None:
            mask = cv2.bitwise_and(mask, roi_mask)

        # findContours mengembalikan 3 nilai di OpenCV 3, 2 di versi berikutnya.
        contours = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[-2]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < p["min_area"]:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            u = int(round(moments["m10"] / moments["m00"]))
            v = int(round(moments["m01"] / moments["m00"]))
            obj = {
                "label": label,
                "center_px": (u, v),
                "area_px2": float(area),
                "bbox": tuple(int(n) for n in cv2.boundingRect(contour)),
            }
            reason = None
            if inner is not None:  # objek terpotong ROI dilaporkan sebagai roi_edge
                pts = contour.reshape(-1, 2)
                if (inner[pts[:, 1], pts[:, 0]] == 0).any():
                    reason = "roi_edge"
            reason = reason or _shape_reason(contour, area, p)
            if reason:
                obj["reason"] = reason
                rejected.append(obj)
            else:
                candidates.append(obj)

    ambiguous = set()
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            a, b = candidates[i], candidates[j]
            if a["label"] != b["label"] and _overlap(a["bbox"], b["bbox"]) > p["max_color_overlap"]:
                ambiguous.update((i, j))
    detections = []
    for i, obj in enumerate(candidates):
        if i in ambiguous:
            obj["reason"] = "ambiguous_color"
            rejected.append(obj)
        else:
            detections.append(obj)
    return sorted(detections, key=lambda item: item["center_px"][0])


def annotate(frame, detections, colors):
    """Menggambar hasil deteksi tanpa mengubah citra asli."""
    result = frame.copy()
    for obj in detections:
        x, y, w, h = obj["bbox"]
        u, v = obj["center_px"]
        color = tuple(colors[obj["label"]].get("bgr", (255, 255, 255)))
        cv2.rectangle(result, (x, y), (x + w - 1, y + h - 1), color, 2)
        cv2.circle(result, (u, v), 4, (20, 20, 20), -1)
        text = "{} ({}, {})".format(obj["label"], u, v)
        origin = (x, max(16, y - 8))
        cv2.putText(result, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(result, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return result
