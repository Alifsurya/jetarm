"""Live vision on camera, image, video or folder (Step 03 + 06). No robot motion.

One automatic mode: LAB Color Blocks + classical Waste Cards (needs the local reference sheet),
fused to one detection per object, one stable target per cycle. --color-only is for debugging.

  python live_vision.py run --source 0 --workspace config/workspace_<id>.json
  python live_vision.py run --source dataset_jetarm/merah --no-display
  python live_vision.py roi --frame <empty_map_frame.jpg> --out config/workspace_<id>.json \
      --workspace-id <id> --map-id <map> --pose-id <pose>
Only one process may own the camera; close capture tools first.
"""
import argparse
import json
import sys
import time

import cv2
import numpy as np

from vision.color_detector import annotate, load_profile
from vision.live import FrameSource, Stabilizer, open_capture, process, select_target
from vision.workspace import draw_workspace, load_workspace, save_workspace, workspace_mask
import waste_dataset as wd
from waste_recognition import build_matcher


def overlay(frame, dets, profile, ws, state, fps, target=None):
    img = frame.copy()
    if ws:
        draw_workspace(img, ws)
    img = annotate(img, [d for d in dets if d["detector"] == "lab_color"], profile["colors"])
    for d in dets:
        x, y, w, h = d["bbox"]
        if d["detector"] != "lab_color":
            cv2.polylines(img, [np.int32(d["quad_px"])], True, (0, 200, 255), 2)
            cv2.putText(img, "%s/%s" % (d["item_id"], d["class_id"]), (x, max(16, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
        cv2.putText(img, "%s%s" % ("STABLE " if d["stable"] else "", d.get("drop_zone") or ""),
                    (x, y + h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 2)
    if target is not None:
        cx, cy = (int(v) for v in target["center_px"])
        cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
        cv2.putText(img, "TARGET (vision only, not calibrated)", (cx + 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    text = "%s | %.1f FPS | %s" % (state, fps, "ROI" if ws else "NO_WORKSPACE (not actionable)")
    cv2.putText(img, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def run(args):
    profile = load_profile(args.colors)
    ws = load_workspace(args.workspace) if args.workspace else None
    cap, kind = open_capture(args.source)
    src = FrameSource(cap, kind, stale_s=args.stale_s, fail_limit=args.fail_limit)
    stab = Stabilizer(args.min_hits, args.max_dist)
    waste = None
    if args.color_only:
        zones = wd.load_config(args.waste_config)["drop_zones"]
    else:
        waste, cfg = build_matcher(args.waste_config, args.sheet)
        zones = cfg["drop_zones"]
    mask, fps, last, target = None, 0.0, time.monotonic(), None
    summary = {"source_kind": kind, "mode": "color_only" if args.color_only else "auto",
               "frames": 0, "states": {}, "detections": 0, "stable": 0, "targets": {},
               "rejected": {}, "workspace": (ws or {}).get("meta", {}).get("workspace_id", "NONE")}
    log = open(args.log, "w", encoding="utf-8") if args.log else None
    try:
        while args.max_frames <= 0 or summary["frames"] < args.max_frames:
            state, frame, ts, fid = src.read()
            summary["states"][state] = summary["states"].get(state, 0) + 1
            if state in ("DISCONNECTED", "ENDED"):
                print("source %s: %s" % (state, args.source))
                break
            if state == "OK" and ws is not None and mask is None:
                mask = workspace_mask(ws, frame.shape)  # raises on size mismatch
            dets, rej = process(frame, state, ts, fid, profile, mask, stab, waste, zones)
            target = select_target(dets, target["track_id"] if target else None)
            if target:
                summary["targets"][target["class_id"]] = summary["targets"].get(target["class_id"], 0) + 1
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1.0 / max(now - last, 1e-6)
            last = now
            summary["frames"] += 1
            summary["detections"] += len(dets)
            summary["stable"] += sum(d["stable"] for d in dets)
            for r in rej:
                summary["rejected"][r["reason"]] = summary["rejected"].get(r["reason"], 0) + 1
            if log:
                log.write(json.dumps({"frame_id": fid, "state": state, "fps": round(fps, 1),
                                      "detections": dets, "target_track": target and target["track_id"],
                                      "rejected": [(r.get("label"), r["reason"]) for r in rej]})
                          + "\n")
            if not args.no_display:
                shown = overlay(frame, dets, profile, ws, state, fps, target) if frame is not None else \
                    np.zeros((240, 320, 3), np.uint8)
                if frame is None:
                    cv2.putText(shown, state, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("JetArm live vision - Q keluar", shown)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        src.release()
        if log:
            log.close()
        if not args.no_display:
            cv2.destroyAllWindows()
    summary["fps_last"] = round(fps, 1)
    print(json.dumps(summary))
    return 0


def roi_tool(args):
    """Click points; N closes a polygon (first = ROI, next = exclusion zones); U undo; S save; Q quit."""
    frame = cv2.imread(args.frame)
    if frame is None:
        raise SystemExit("cannot read %s" % args.frame)
    polys, cur = [], []
    win = "ROI: klik titik | N tutup poligon | U undo | S simpan | Q keluar"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda e, x, y, f, p: cur.append([x, y]) if e == cv2.EVENT_LBUTTONDOWN else None)
    while True:
        img = frame.copy()
        for i, p in enumerate(polys):
            cv2.polylines(img, [np.int32(p)], True, (0, 255, 255) if i == 0 else (0, 0, 0), 2)
        for x, y in cur:
            cv2.circle(img, (x, y), 3, (0, 0, 255), -1)
        cv2.imshow(win, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("n"), ord("N")) and len(cur) >= 3:
            polys.append(list(cur))
            del cur[:]
        elif k in (ord("u"), ord("U")) and cur:
            cur.pop()
        elif k in (ord("s"), ord("S")) and polys:
            h, w = frame.shape[:2]
            ws = {"meta": {"workspace_id": args.workspace_id, "status": "DRAWN_UNVERIFIED",
                           "map_id": args.map_id, "camera_pose_id": args.pose_id,
                           "source_frame": args.frame},
                  "frame_size": [w, h], "roi": polys[0],
                  "exclude": [{"name": "exclude_%d" % i, "polygon": p} for i, p in enumerate(polys[1:], 1)]}
            backup = save_workspace(args.out, ws)
            print("saved %s%s; rename exclude_N to marker/base/drop/tag in the JSON"
                  % (args.out, " (backup %s)" % backup if backup else ""))
        elif k in (ord("q"), ord("Q"), 27):
            break
    cv2.destroyAllWindows()
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--source", default="0", help="camera index, image, folder, video or pipeline")
    r.add_argument("--colors", default="config/colors.json")
    r.add_argument("--workspace", help="ROI config; without it the view is NO_WORKSPACE")
    r.add_argument("--min-hits", type=int, default=3)
    r.add_argument("--max-dist", type=float, default=20.0)
    r.add_argument("--stale-s", type=float, default=1.0)
    r.add_argument("--fail-limit", type=int, default=5)
    r.add_argument("--max-frames", type=int, default=0)
    r.add_argument("--no-display", action="store_true")
    r.add_argument("--log", help="JSON lines per frame")
    r.add_argument("--waste-config", default="config/waste_items.json")
    r.add_argument("--sheet", help="Waste Card reference sheet (default from waste config)")
    r.add_argument("--color-only", action="store_true", help="debug: skip Waste Card recognition")
    o = sub.add_parser("roi")
    o.add_argument("--frame", required=True, help="empty-map frame from the observation pose")
    o.add_argument("--out", required=True)
    o.add_argument("--workspace-id", required=True)
    o.add_argument("--map-id", required=True)
    o.add_argument("--pose-id", required=True)
    args = p.parse_args(argv)
    if args.cmd == "run":
        return run(args)
    if args.cmd == "roi":
        return roi_tool(args)
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main() or 0)
