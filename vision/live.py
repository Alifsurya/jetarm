"""Frame sources with health state, inter-frame stability, and one vision step.

States: OK (fresh frame), STALE (no fresh frame within stale_s or frozen camera),
DISCONNECTED (fail_limit consecutive read failures; sticky, no auto-reconnect), ENDED.
Only OK frames produce detections; anything else clears targets.
"""
import glob
import os
import time
import zlib

import cv2

from vision.color_detector import detect_color_blocks

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
COLOR_CLASS = {"merah": "color_red", "hijau": "color_green", "biru": "color_blue"}


class ImageCapture(object):
    """One image (repeated, replay) or a sorted folder of images (then ended)."""

    def __init__(self, paths, repeat=False):
        self.paths, self.repeat, self.i = paths, repeat, 0

    def isOpened(self):
        return bool(self.paths)

    def read(self):
        if self.i >= len(self.paths):
            if not self.repeat:
                return False, None
            self.i = 0
        frame = cv2.imread(self.paths[self.i])
        self.i += 1
        return frame is not None, frame

    def release(self):
        pass


def open_capture(spec):
    """Return (capture, kind). spec: camera index, image, folder, video file or pipeline."""
    if spec.isdigit():
        return cv2.VideoCapture(int(spec)), "camera"
    if os.path.isdir(spec):
        paths = sorted(p for p in glob.glob(os.path.join(spec, "*")) if p.lower().endswith(IMG_EXT))
        return ImageCapture(paths), "folder"
    if spec.lower().endswith(IMG_EXT):
        return ImageCapture([spec] if os.path.isfile(spec) else [], repeat=True), "image"
    if os.path.isfile(spec):
        return cv2.VideoCapture(spec), "video"
    return cv2.VideoCapture(spec), "camera"  # e.g. GStreamer/device path


class FrameSource(object):
    def __init__(self, cap, kind="camera", stale_s=1.0, fail_limit=5, clock=time.monotonic):
        self.cap, self.kind, self.stale_s, self.fail_limit, self.clock = cap, kind, stale_s, fail_limit, clock
        self.frame_id, self.fails, self.state = 0, 0, "OK"
        self.last_read = clock()
        self.last_sum, self.same_since = None, None
        if not cap.isOpened():
            self.state = "DISCONNECTED"

    def read(self):
        """Return (state, frame or None, timestamp, frame_id)."""
        now = self.clock()
        if self.state in ("DISCONNECTED", "ENDED"):
            return self.state, None, now, self.frame_id
        ok, frame = self.cap.read()
        if not ok or frame is None:
            if self.kind in ("video", "folder"):
                self.state = "ENDED"
            else:
                self.fails += 1
                self.state = "DISCONNECTED" if self.fails >= self.fail_limit else "STALE"
            return self.state, None, now, self.frame_id
        self.fails = 0
        gap, self.last_read = now - self.last_read, now
        if self.kind == "camera":  # frozen driver buffer = stale, not fresh
            s = zlib.crc32(cv2.resize(frame, (32, 24)).tobytes())
            if s == self.last_sum:
                if now - self.same_since > self.stale_s:
                    self.state = "STALE"
                    return self.state, None, now, self.frame_id
            else:
                self.last_sum, self.same_since = s, now
        if self.kind == "camera" and self.frame_id and gap > self.stale_s:
            self.state = "STALE"  # read blocked too long: drop this frame once
            return self.state, None, now, self.frame_id
        self.frame_id += 1
        self.state = "OK"
        return self.state, frame, now, self.frame_id

    def release(self):
        self.cap.release()


class Stabilizer(object):
    """Stable = same label within max_dist px for min_hits consecutive frames."""

    def __init__(self, min_hits=3, max_dist=20.0):
        self.min_hits, self.max_dist = min_hits, max_dist
        self.tracks, self.next_id = [], 1

    def reset(self):
        self.tracks = []

    def update(self, detections):
        unmatched = list(self.tracks)
        kept = []
        for d in detections:
            best, dist = None, self.max_dist
            for t in unmatched:
                if t["label"] != d["label"]:
                    continue
                e = ((t["center"][0] - d["center_px"][0]) ** 2 +
                     (t["center"][1] - d["center_px"][1]) ** 2) ** 0.5
                if e <= dist:
                    best, dist = t, e
            if best is None:
                best = {"id": self.next_id, "label": d["label"], "hits": 0}
                self.next_id += 1
            else:
                unmatched.remove(best)
            best["hits"] += 1
            best["center"] = d["center_px"]
            kept.append(best)
            d["track_id"], d["stable"] = best["id"], best["hits"] >= self.min_hits
        self.tracks = kept  # a track missed for one frame is dropped
        return detections


def process(frame, state, ts, frame_id, profile, mask, stabilizer):
    """One vision step -> (detections, rejected). valid stays False until Step 07 calibration."""
    if state != "OK":
        stabilizer.reset()
        return [], []
    rejected = []
    dets = detect_color_blocks(frame, profile["colors"], roi=mask, rejected=rejected,
                               **profile["params"])
    stabilizer.update(dets)
    for d in dets:
        d.update({"frame_id": frame_id, "timestamp": ts, "detector": "lab_color",
                  "class_id": COLOR_CLASS.get(d["label"], "unknown"), "valid": False,
                  "reason": "not_calibrated"})
    return dets, rejected
