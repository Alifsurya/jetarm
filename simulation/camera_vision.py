"""SIM-03: virtual JetArm camera frames -> existing OpenCV pipeline (no PyBullet import here).

Recognition input is the rendered RGB frame only: Color Blocks by LAB + contour, Waste Cards by
ORB + homography + NCC (vision.live.process, the same code as live_vision.py). No class/body id,
ground-truth pose or segmentation mask is used; ground truth only scores results in evaluate().

ROI and the pixel->world homography come from the map geometry seen by the virtual camera (like
drawing the ROI / measuring map points on a real empty-map frame). All of it is SIM_ONLY: never
written to config/calibration_*.json or workspace files, never used by hardware code.
"""
import time

import cv2
import numpy as np

from vision.calibration import fit_homography, px_to_plane, residuals_mm
from vision.color_detector import load_profile
from vision.live import Stabilizer, process
from simulation import model

LIGHTINGS = ("normal", "dim", "bright", "shadow")


def project(view, proj, size, xyz):
    """World points (n, 3) -> pixel (n, 2) for PyBullet column-major view/projection matrices."""
    w, h = size
    V, P = (np.asarray(m, np.float64).reshape(4, 4).T for m in (view, proj))
    pts = np.hstack([np.asarray(xyz, np.float64).reshape(-1, 3), np.ones((len(xyz), 1))])
    clip = (P.dot(V).dot(pts.T)).T
    ndc = clip[:, :2] / clip[:, 3:4]
    return np.stack([(ndc[:, 0] + 1) * w / 2.0, (1 - ndc[:, 1]) * h / 2.0], axis=1)


def _corners(rect, z):
    (cx, cy), (sx, sy) = rect["center"], rect["size"]
    return [[cx + a * sx / 2, cy + b * sy / 2, z] for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def workspace(cfg, view, proj, size):
    """vision.workspace dict: ROI = recognition area (hull of map plane and block-top plane, so block
    tops seen in perspective stay inside), exclusion = calibration marker (map plane)."""
    ar = model.areas(cfg)
    z = max(cfg["vision"]["plane_z_m"].values())  # area on the map up to the top of the tallest block
    floor, top = _corners(ar["RECOGNITION"], 0.0), _corners(ar["RECOGNITION"], z)
    clip = lambda pts: [[min(max(round(float(u), 1), 0), size[0] - 1), min(max(round(float(v), 1), 0), size[1] - 1)]
                        for u, v in pts]
    return {"meta": {"workspace_id": "sim3d_virtual", "status": "SIM_ONLY", "camera_pose_id": "sim_observe_pose"},
            "frame_size": list(size),
            "roi": clip(cv2.convexHull(np.float32(project(view, proj, size, top + floor))).reshape(-1, 2)),
            "exclude": [{"name": "marker", "polygon": clip(project(view, proj, size,
                                                                     _corners(ar["CALIBRATION_MARKER"], 0.0)))}]}


def fit_plane(cfg, view, proj, size, z):
    """Homography px -> world xy on plane z with the existing vision.calibration code, from map points
    (recognition-area + marker corners); validated on independent points (edge midpoints, inner)."""
    ar = model.areas(cfg)
    rec = ar["RECOGNITION"]
    (cx, cy), (sx, sy) = rec["center"], rec["size"]
    cal_xyz = _corners(rec, z) + _corners(ar["CALIBRATION_MARKER"], z)
    val_xyz = [[cx + sx / 2, cy, z], [cx, cy - sy / 2, z], [cx - sx / 4, cy + sy / 4, z]]
    pts = lambda xyz: [{"px": [float(a) for a in px], "xy_m": q[:2]} for px, q in zip(project(view, proj, size, xyz), xyz)]
    cal, val = pts(cal_xyz), pts(val_xyz)
    H = fit_homography(cal)
    return {"H": H, "plane_z_m": z, "residual_cal": residuals_mm(H, cal), "residual_val": residuals_mm(H, val)}


def calibration(cfg, view, proj, size):
    """Per-detector homography on the plane of that block's top face (vision.plane_z_m)."""
    return {det: fit_plane(cfg, view, proj, size, z) for det, z in cfg["vision"]["plane_z_m"].items()}


class VirtualVision(object):
    """One vision step per virtual frame: existing process() + world xy from the sim calibration."""

    def __init__(self, cfg, matcher, drop_zones, ws, cal):
        v = cfg["vision"]
        self.profile = load_profile(model._abs(v["colors"]))
        self.waste, self.zones, self.ws, self.cal = matcher, drop_zones, ws, cal
        self.stab = Stabilizer(v["min_hits"], v["max_dist_px"])
        self.mask, self.fid, self.fps, self.last = None, 0, 0.0, None

    def step(self, rgb):
        """RGB frame -> (detections, rejected, BGR frame). Detection gains world_xy_m (+ world_z_m)."""
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if self.mask is None:
            from vision.workspace import workspace_mask
            self.mask = workspace_mask(self.ws, frame.shape)
        self.fid += 1
        ts = time.monotonic()
        dets, rej = process(frame, "OK", ts, self.fid, self.profile, self.mask, self.stab, self.waste, self.zones)
        for d in dets:
            c = self.cal[d["detector"]]
            d["world_xy_m"] = [round(float(a), 4) for a in px_to_plane(c["H"], [d["center_px"]])[0]]
            d["world_z_m"] = c["plane_z_m"]
            d["reason"] = "simulation_only"  # never actionable on hardware
        if not dets:
            rej.append({"reason": "no_detection"})
        if self.last is not None and ts > self.last:
            self.fps = 0.8 * self.fps + 0.2 / (ts - self.last) if self.fps else 1.0 / (ts - self.last)
        self.last = ts
        return dets, rej, frame


def draw(frame, dets, rej, ws, fps, lighting):
    """Bounding box, name, category, centre point, world xy, FPS, SIMULATION banner."""
    from vision.workspace import draw_workspace
    img = draw_workspace(frame.copy(), ws)
    for d in rej:
        if "bbox" in d and d.get("reason") not in ("duplicate", "duplicate_of_card", "bad_geometry"):
            x, y, w, h = (int(v) for v in d["bbox"])
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 1)
            cv2.putText(img, d["reason"], (x, y + h + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    for d in dets:
        x, y, w, h = (int(v) for v in d["bbox"])
        col = (0, 200, 0) if d["stable"] else (0, 200, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
        cx, cy = (int(v) for v in d["center_px"])
        cv2.circle(img, (cx, cy), 4, (0, 0, 255), -1)
        name = d.get("item_id") or d["class_id"]
        cat = d["class_id"] if d["detector"] != "lab_color" else "color_block"
        for k, t in enumerate(("%s%s" % (name, "" if d["stable"] else " (unstable)"), cat,
                               "x=%.3f y=%.3f m" % tuple(d["world_xy_m"]))):
            cv2.putText(img, t, (x, max(12, y - 30 + 12 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2)
            cv2.putText(img, t, (x, max(12, y - 30 + 12 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    text = "SIMULATION (virtual camera, %s light) | %.1f FPS | %d objects" % (lighting, fps, len(dets))
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return img


def score(dets, truth, match_mm):
    """Evaluation only: match stable detections to ground truth by world xy distance."""
    res = {"correct": 0, "wrong": 0, "missed": [], "false_accept": 0, "err_mm": []}
    left = list(truth)
    for d in [d for d in dets if d["stable"]]:
        best = min(left, key=lambda t: np.hypot(t["xy"][0] - d["world_xy_m"][0], t["xy"][1] - d["world_xy_m"][1]),
                   default=None)
        e = None if best is None else 1000 * np.hypot(best["xy"][0] - d["world_xy_m"][0], best["xy"][1] - d["world_xy_m"][1])
        if e is None or e > match_mm or best["class_id"] is None:
            res["false_accept"] += 1
            if best is not None and e <= match_mm:
                left.remove(best)
            continue
        left.remove(best)
        ok = d["class_id"] == best["class_id"] and d.get("item_id") == best["item_id"]
        res["correct" if ok else "wrong"] += 1
        res["err_mm"].append(round(float(e), 1))
    res["missed"] = [t["name"] for t in left if t["class_id"] is not None]
    return res


def setup(sim, waste_matcher=None):
    """Observe pose -> virtual camera matrices, sim ROI, sim calibration, VirtualVision."""
    from waste_recognition import build_matcher
    c = sim.cfg["cameras"]["jetarm"]
    sim.reset_pose(c["observe_pose_rad"], c.get("observe_gripper", 0.0))
    view, proj, size = sim.jetarm_view()
    ws, cal = workspace(sim.cfg, view, proj, size), calibration(sim.cfg, view, proj, size)
    matcher, wcfg = waste_matcher or build_matcher(model._abs(sim.cfg["waste_config"]))
    return VirtualVision(sim.cfg, matcher, wcfg["drop_zones"], ws, cal)


def scenes(sim):
    """(names, unknown blocks): 3 objects per scene (the 3 grid cells around the marker that the
    virtual camera sees whole; matcher max_cards = 3); the last scene adds the 2 unknown blocks to a
    known one."""
    names = list(sim.objects)
    colors, cards = names[:3], names[3:]
    out = [([colors[i]] + cards[2 * i:2 * i + 2], []) for i in range(3)] + [(cards[6:9], []), (cards[9:], [])]
    return out + [([colors[2]], [tuple(b) for b in sim.cfg["vision"]["unknown_blocks"]])]


def evaluate(sim, vision, lightings=LIGHTINGS, frames=3, save=None):
    """Every object under every lighting preset; ground truth only for scoring."""
    import os
    summary = {}
    for light in lightings:
        tot = {"correct": 0, "wrong": 0, "missed": [], "false_accept": 0, "err_mm": [], "rejected": {},
               "objects": 0, "unknown_blocks": 0}
        for k, (names, extra) in enumerate(scenes(sim)):
            sim.place(names, extra)
            sim.step(120)  # settle
            vision.stab.reset()
            for _ in range(frames):
                dets, rej, frame = vision.step(sim.jetarm_camera(light))
            truth = sim.ground_truth()
            r = score(dets, truth, sim.cfg["vision"]["match_mm"])
            for key in ("correct", "wrong", "missed", "false_accept"):
                tot[key] += r[key]
            tot["err_mm"] += r["err_mm"]
            tot["objects"] += sum(t["class_id"] is not None for t in truth)
            tot["unknown_blocks"] += sum(t["class_id"] is None for t in truth)
            for d in rej:
                tot["rejected"][d["reason"]] = tot["rejected"].get(d["reason"], 0) + 1
            if save:
                if not os.path.isdir(save):
                    os.makedirs(save)
                cv2.imwrite(os.path.join(save, "%s_scene%d.png" % (light, k)), draw(frame, dets, rej, vision.ws,
                                                                                    vision.fps, light))
        e = tot.pop("err_mm")
        tot["xy_err_mm"] = {"mean": round(float(np.mean(e)), 1), "max": round(float(np.max(e)), 1)} if e else None
        summary[light] = tot
    return summary


def fit_colors(sim, out_path, margin=(25, 12, 12)):
    """SIM_ONLY LAB profile for the virtual camera (like Step 02 sampling): one calibration scene
    with the 3 blocks (other positions than the evaluation scenes), a 10x10 px patch at each block's
    projected top centre under every lighting preset, min/max + margin. Ground truth positions only
    mark the sample patch, as an operator's labelled box would; never used by recognition."""
    from vision.color_detector import save_profile
    names = {"color_red": ("merah", [0, 0, 255]), "color_green": ("hijau", [0, 255, 0]), "color_blue": ("biru", [255, 0, 0])}
    c = sim.cfg["cameras"]["jetarm"]
    sim.reset_pose(c["observe_pose_rad"], c.get("observe_gripper", 0.0))
    view, proj, size = sim.jetarm_view()
    sim.place(["color_blue", "color_red", "color_green"])  # order differs from the evaluation scenes
    sim.step(120)
    z = sim.cfg["vision"]["plane_z_m"]["lab_color"]
    samples = {}
    for light in LIGHTINGS:
        lab = cv2.cvtColor(cv2.cvtColor(sim.jetarm_camera(light), cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB)
        for t in sim.ground_truth():
            u, v = (int(a) for a in project(view, proj, size, [[t["xy"][0], t["xy"][1], z]])[0])
            samples.setdefault(t["name"], []).append(lab[v - 5:v + 5, u - 5:u + 5].reshape(-1, 3))
    colors = {}
    for n, (label, bgr) in names.items():
        px = np.vstack(samples[n]).astype(int)
        colors[label] = {"lower": [int(max(0, a - m)) for a, m in zip(px.min(0), margin)],
                         "upper": [int(min(255, a + m)) for a, m in zip(px.max(0), margin)], "bgr": bgr}
    profile = {"meta": {"profile_id": "sim3d_virtual_v1", "status": "SIM_ONLY_VIRTUAL_CAMERA",
                        "source": "simulate_3d.py --fit-colors: PyBullet virtual camera, lighting presets %s, "
                                  "min/max of 10x10 px patches + margin %s; not a JetArm camera profile"
                                  % (list(LIGHTINGS), list(margin))},
               "params": {"min_area": 4000},  # px^2: block tops are > 7400, red print on a card ~700
               "colors": colors}
    save_profile(out_path, profile)
    return profile
