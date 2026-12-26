"""Classical Waste Card recognition: ORB + RANSAC homography, rectify, template NCC verify.

Pipeline per frame (BGR uint8):
  1. preprocess: gray + CLAHE (default; or equalize/none) for lighting changes
  2. ORB keypoints inside the ROI mask, matched to each of the 12 card templates (ratio test)
  3. RANSAC homography template->frame per template; geometric checks on the projected quad
     (convex, area, side ratio) handle rotation, scale and perspective
  4. rectify the quad back to template size, normalized cross-correlation (TM_CCOEFF_NORMED,
     gain/offset invariant) against all 12 templates
  5. accept only if inliers >= min_inliers, NCC >= min_ncc, NCC margin to the runner-up
     >= min_margin and ORB and NCC agree on the item; otherwise rejected unknown/ambiguous
  6. repeat 2-5 outside the accepted cards until nothing new is found: strong cards use up the
     ORB budget and the top_k places, which hid weaker cards next to them
Output: item_id, class_id (=category), bbox/center in full-frame px, scores, timing.
Scores are not probabilities; thresholds are synthetic-dev defaults until real validation.
Python 3.6 / OpenCV 3 compatible.
"""
import time

import cv2
import numpy as np

# Thresholds from `waste_recognition.py tune` on the synthetic tune split (Step 05, 2026-12-24);
# provisional until real JetArm validation.
DEFAULTS = {
    "nfeatures": 1500,      # frame ORB budget
    "ratio": 0.8,           # Lowe ratio test
    "min_inliers": 10,      # RANSAC inliers for a candidate
    "ransac_px": 5.0,
    "min_ncc": 0.30,        # rectified-card correlation with the best template
    "min_margin": 0.12,     # best minus second-best NCC (ambiguity)
    "min_side_px": 40,
    "max_side_ratio": 3.0,  # longest/shortest quad side (perspective sanity)
    "max_cards": 3,
    "top_k": 4,             # only the templates with most ratio-test matches get RANSAC
    "ransac_iters": 500,
    "preprocess": "clahe",  # clahe | equalize | none
}


def merge_params(params):
    p = dict(DEFAULTS)
    for k, v in (params or {}).items():
        if k not in DEFAULTS:
            raise ValueError("unknown waste matcher param %s" % k)
        p[k] = v
    return p


def preprocess(img, mode="clahe"):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if mode == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if mode == "equalize":
        return cv2.equalizeHist(gray)
    if mode == "none":
        return gray
    raise ValueError("unknown preprocess mode %s" % mode)


def _orb(n):
    return cv2.ORB_create(nfeatures=n, edgeThreshold=15, patchSize=15, fastThreshold=10)


class WasteMatcher(object):
    def __init__(self, cards, classes, **params):
        """cards: {item_id: BGR square crop}; classes: config 'classes' list (id/item_id/category)."""
        self.p = merge_params(params)
        if hasattr(cv2, "ocl"):  # laptop cv2 5.x: first ORB call spent ~29 s on OpenCL init
            cv2.ocl.setUseOpenCL(False)
        self.classes = [c for c in classes if c["item_id"] in cards]
        if not self.classes:
            raise ValueError("no templates")
        self.orb = _orb(self.p["nfeatures"])
        torb = _orb(500)
        self.templates = []
        for c in self.classes:
            g = preprocess(cards[c["item_id"]], self.p["preprocess"])
            kp, des = torb.detectAndCompute(g, None)
            if des is None or len(kp) < self.p["min_inliers"]:
                raise ValueError("template %s has too few features" % c["item_id"])
            self.templates.append({"cls": c, "gray": g, "kp": kp, "des": des})
        self.side = self.templates[0]["gray"].shape[0]
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def _candidates(self, kp, des):
        matched = []
        for i, t in enumerate(self.templates):
            pairs = self.matcher.knnMatch(t["des"], des, k=2)
            good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < self.p["ratio"] * m[1].distance]
            if len(good) >= self.p["min_inliers"]:
                matched.append((len(good), i, good))
        matched.sort(key=lambda c: -c[0])
        out = []
        for _, i, good in matched[:self.p["top_k"]]:
            t = self.templates[i]
            src = np.float32([t["kp"][m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, self.p["ransac_px"],
                                        maxIters=int(self.p["ransac_iters"]))
            if H is None:
                continue
            n = int(inl.sum())
            if n >= self.p["min_inliers"]:
                out.append((n, i, H, inl.ravel().astype(bool), [m.trainIdx for m in good]))
        out.sort(key=lambda c: -c[0])
        return out

    def _quad_reason(self, quad, shape, inner):
        if not np.all(np.isfinite(quad)) or not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
            return "bad_geometry"
        sides = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
        if sides.min() < self.p["min_side_px"] or sides.max() / sides.min() > self.p["max_side_ratio"]:
            return "bad_geometry"
        h, w = shape[:2]
        if quad[:, 0].min() < 0 or quad[:, 1].min() < 0 or quad[:, 0].max() >= w or quad[:, 1].max() >= h:
            return "partial"
        if inner is not None:
            for x, y in quad.astype(int):
                if inner[y, x] == 0:
                    return "roi_edge"
        return None

    def _ncc(self, gray, H):
        s = self.side
        rect = cv2.warpPerspective(gray, np.linalg.inv(H), (s, s))
        rect = preprocess(rect, self.p["preprocess"])  # gray is the raw frame: preprocess once
        return [float(cv2.matchTemplate(rect, t["gray"], cv2.TM_CCOEFF_NORMED)[0, 0])
                for t in self.templates]

    def detect(self, frame, roi=None, rejected=None):
        """-> list of detections (accepted only); rejected list gets candidates with reason.

        roi: uint8 mask (255 = recognition area, exclusion zones 0) from vision.workspace.
        """
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("invalid BGR uint8 frame")
        t0 = time.perf_counter()
        rejected = [] if rejected is None else rejected
        if roi is not None and roi.shape != frame.shape[:2]:
            raise ValueError("ROI mask size differs from frame")
        inner = None if roi is None else cv2.erode(roi, np.ones((5, 5), np.uint8))
        raw = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = preprocess(raw, self.p["preprocess"])
        dets, mask = [], None if roi is None else roi.copy()
        while True:
            new = self._pass(raw, gray, mask, inner, self.p["max_cards"] - len(dets), rejected)
            dets += new
            if not new or len(dets) >= self.p["max_cards"]:
                break
            if mask is None:
                mask = np.full(raw.shape, 255, np.uint8)
            for d in new:
                cv2.fillConvexPoly(mask, np.int32(d["quad_px"]), 0)
        # a candidate rejected in one pass but accepted in a later one is not a reject
        rejected[:] = [r for r in rejected if "quad_px" not in r or not any(
            cv2.pointPolygonTest(np.float32(d["quad_px"]).reshape(-1, 1, 2), tuple(r["center_px"]), False) >= 0
            for d in dets)]
        if not dets and not rejected:
            rejected.append({"reason": "unknown", "inliers": 0})
        ms = (time.perf_counter() - t0) * 1000
        for d in dets + rejected:
            d["infer_ms"] = round(ms, 2)
        return dets

    def _pass(self, raw, gray, mask, inner, limit, rejected):
        """One ORB + homography + NCC search inside mask -> up to limit accepted cards."""
        kp, des = self.orb.detectAndCompute(gray, mask)
        dets = []
        used = np.zeros(len(kp), bool)
        if des is not None and len(kp) >= self.p["min_inliers"]:
            corners = np.float32([[0, 0], [self.side, 0], [self.side, self.side],
                                  [0, self.side]]).reshape(-1, 1, 2)
            for n, i, H, inl, idx in self._candidates(kp, des):
                if len(dets) >= limit:
                    break
                own = [k for k, ok in zip(idx, inl) if ok]
                if used[own].sum() > len(own) // 2:
                    continue  # same card region already explained by a stronger candidate
                quad = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
                cand = self._record(quad, H, n, self.templates[i]["cls"])
                reason = self._quad_reason(quad, raw.shape, inner)
                if reason is None:
                    scores = self._ncc(raw, H)
                    order = np.argsort(scores)[::-1]
                    best, second = scores[order[0]], scores[order[1]] if len(order) > 1 else -1.0
                    cand.update({"ncc": round(best, 3), "ncc_margin": round(best - second, 3),
                                 "ncc_item": self.templates[order[0]]["cls"]["item_id"]})
                    if best < self.p["min_ncc"]:
                        reason = "unknown"
                    elif best - second < self.p["min_margin"] or order[0] != i:
                        reason = "ambiguous"
                used[own] = True
                if reason:
                    cand["reason"] = reason
                    rejected.append(cand)
                else:
                    dets.append(cand)
        return dets

    def _record(self, quad, H, n, cls):
        x0, y0 = quad.min(axis=0)
        x1, y1 = quad.max(axis=0)
        h = self.side / 2.0  # card center under perspective = projected template center
        c = cv2.perspectiveTransform(np.float32([[[h, h]]]), H).ravel()
        return {"detector": "waste_orb_ncc", "item_id": cls["item_id"], "class_id": cls["category"],
                "yolo_id": cls["id"], "inliers": n,
                "quad_px": [[round(float(a), 1) for a in q] for q in quad],
                "bbox_xyxy_px": [round(float(v), 1) for v in (x0, y0, x1, y1)],
                "center_px": [round(float(v), 1) for v in c],
                "bbox_semantics": "card_face", "valid": False, "reason": None}
