"""Classical Waste Card recognition: ORB + RANSAC homography, rectify, template NCC verify.

Pipeline per frame (BGR uint8):
  1. preprocess: gray + CLAHE (default; or equalize/none) for lighting changes
  2. ORB keypoints inside the ROI mask, matched to each of the 12 card templates (ratio test, then only
     the matches that agree on the card's rotation and centre; a looser ratio if no card is found)
  3. RANSAC homography template->frame per template; geometric checks on the projected quad
     (convex, area, side ratio) handle rotation, scale and perspective
  4. rectify the quad back to template size, normalized cross-correlation (TM_CCOEFF_NORMED,
     gain/offset invariant) against all 12 templates
  5. accept only if inliers >= min_inliers, NCC >= min_ncc, NCC margin to the runner-up
     >= min_margin and ORB and NCC agree on the item; otherwise rejected unknown/ambiguous
  6. repeat 2-5 outside the accepted cards until nothing new is found: strong cards use up the
     ORB budget, which hid weaker cards next to them
Output: item_id, class_id (=category), bbox/center in full-frame px, scores, timing.
Scores are not probabilities; thresholds are synthetic-dev defaults until real validation.
Python 3.6 / OpenCV 3 compatible.
"""
import time
from multiprocessing.pool import ThreadPool

import cv2
import numpy as np

# Thresholds from `waste_recognition.py tune` on the synthetic tune split (Step 05, 2026-12-24);
# provisional until real JetArm validation.
DEFAULTS = {
    "nfeatures": 1500,      # frame ORB budget
    "ratio": 0.8,           # Lowe ratio test
    "ratio_retry": 0.85,    # second try when the first finds no card (small print, e.g. storage_battery)
    "angle_tol": 25.0,      # deg, matches must agree on the card rotation
    "center_tol": 0.4,      # card sides, matches must agree on the card centre
    "min_inliers": 10,      # RANSAC inliers for a candidate
    "retry_inliers": 15,    # the looser ratio needs more: tune split has true cards >= 21, false ones <= 13
    "ransac_px": 5.0,
    "min_ncc": 0.30,        # rectified-card correlation with the best template
    "min_margin": 0.12,     # best minus second-best NCC (ambiguity)
    "min_side_px": 40,
    "max_side_ratio": 3.0,  # longest/shortest quad side (perspective sanity)
    "max_cards": 3,
    "top_k": 12,            # only the templates with most matches get RANSAC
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
    pool = None  # threads shared by all matchers of the process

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
        first = 0
        for t in self.templates:
            t.update(first=first, angle=np.float32([k.angle for k in t["kp"]]), pt=np.float32([k.pt for k in t["kp"]]),
                     size=np.float32([k.size for k in t["kp"]]))
            first += len(t["kp"])
        self.all_des = np.vstack([t["des"] for t in self.templates])
        WasteMatcher.pool = WasteMatcher.pool or ThreadPool(4)  # OpenCV releases the GIL; same results as in a loop
        self.side = self.templates[0]["gray"].shape[0]
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def _match(self, des):
        """Per template the two nearest frame descriptors of each of its features (one call: faster)."""
        pairs = self.matcher.knnMatch(self.all_des, des, k=2)
        out, i = [], 0
        for t in self.templates:
            out.append(pairs[i:i + len(t["kp"])])
            i += len(t["kp"])
        return out

    def _candidates(self, kp, des, ratio=None, pairs=None):
        ratio, pairs = ratio or self.p["ratio"], pairs or self._match(des)
        frame_angle, frame_size = np.float32([k.angle for k in kp]), np.float32([k.size for k in kp])
        frame_pt = np.float32([k.pt for k in kp])
        need = self.p["min_inliers"] if ratio <= self.p["ratio"] else self.p["retry_inliers"]
        matched = []
        for i, t in enumerate(self.templates):
            good = [m[0] for m in pairs[i] if len(m) == 2 and m[0].distance < ratio * m[1].distance]
            if len(good) < need:
                continue
            # features of one card agree on its rotation and centre, wrong matches on neither: keep the largest group
            q = np.array([m.queryIdx for m in good]) - t["first"]
            k = np.array([m.trainIdx for m in good])
            turn = frame_angle[k] - t["angle"][q]
            near = np.abs((turn[:, None] - turn[None, :] + 180) % 360 - 180) < self.p["angle_tol"]
            scale, a = frame_size[k] / t["size"][q], np.deg2rad(turn)
            x, y = (self.side / 2.0 - t["pt"][q]).T * scale
            center = frame_pt[k] + np.stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)], axis=1)
            near &= (np.linalg.norm(center[:, None] - center[None, :], axis=2)
                     < self.p["center_tol"] * self.side * scale[:, None])
            keep = near[near.sum(axis=1).argmax()]
            if keep.sum() >= need:
                matched.append((int(keep.sum()), i, q[keep], k[keep]))
        matched.sort(key=lambda m: -m[0])

        def fit(m):
            _, i, q, k = m
            H, inl = cv2.findHomography(self.templates[i]["pt"][q].reshape(-1, 1, 2), frame_pt[k].reshape(-1, 1, 2),
                                        cv2.RANSAC, self.p["ransac_px"], maxIters=int(self.p["ransac_iters"]))
            return None if H is None else (int(inl.sum()), i, H, inl.ravel().astype(bool), k)
        out = [r for r in self.pool.map(fit, matched[:self.p["top_k"]]) if r and r[0] >= need]
        out.sort(key=lambda r: -r[0])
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
        if des is None or len(kp) < self.p["min_inliers"]:
            return dets
        pairs = self._match(des)
        corners = np.float32([[0, 0], [self.side, 0], [self.side, self.side],
                              [0, self.side]]).reshape(-1, 1, 2)
        for ratio in (self.p["ratio"], self.p["ratio_retry"]):
            used = np.zeros(len(kp), bool)
            for n, i, H, inl, idx in self._candidates(kp, des, ratio, pairs):
                if len(dets) >= limit:
                    break
                own = idx[inl]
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
            if dets:
                break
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
