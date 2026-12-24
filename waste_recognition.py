"""Step 04 classical Waste Card recognition CLI (ORB + homography + rectified NCC).

  run   --source <image|folder> [--workspace ws.json] [--out dir]  -> JSON lines (+ overlays)
  eval  --dataset waste_dataset_synth_v1 [--every 10 --offset 5] [--exclude-item X]
        [--negatives dir ...] [--json report.json]

Synthetic evaluation is a pipeline sanity check only: same artwork as the templates, not
JetArm camera accuracy. Real-camera evaluation is PENDING_HARDWARE.
"""
import argparse
import collections
import csv
import json
import os
import sys

import cv2
import numpy as np

import waste_dataset as wd
from vision.waste_matcher import WasteMatcher
from vision.workspace import load_workspace, workspace_mask

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def build_matcher(config, sheet=None, exclude=(), params=None):
    cfg = wd.load_config(config)
    img, _ = wd.load_sheet(sheet or cfg["source"]["default_path"], cfg)
    cards = {k: v for k, v in wd.crop_cards(img, cfg).items() if k not in exclude}
    return WasteMatcher(cards, cfg["classes"], **(params or {})), cfg


def list_images(src):
    if os.path.isdir(src):
        return sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(IMG_EXT))
    return [src]


def draw(img, dets, rejected):
    for d in rejected:
        if "quad_px" in d:
            cv2.polylines(img, [np.int32(d["quad_px"])], True, (0, 0, 255), 1)
    for d in dets:
        cv2.polylines(img, [np.int32(d["quad_px"])], True, (0, 255, 0), 2)
        cx, cy = (int(v) for v in d["center_px"])
        cv2.circle(img, (cx, cy), 4, (0, 255, 0), -1)
        cv2.putText(img, "%s/%s %.2f" % (d["item_id"], d["class_id"], d["ncc"]),
                    (cx - 60, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return img


def cmd_run(args):
    m, _ = build_matcher(args.config, args.sheet)
    ws = load_workspace(args.workspace) if args.workspace else None
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    for path in list_images(args.source):
        img = cv2.imread(path)
        if img is None:
            print(json.dumps({"source": path, "error": "unreadable"}))
            continue
        rej = []
        dets = m.detect(img, roi=workspace_mask(ws, img.shape) if ws else None, rejected=rej)
        print(json.dumps({"source": path, "detections": dets,
                          "rejected": [{k: r.get(k) for k in ("reason", "item_id", "inliers", "ncc")}
                                       for r in rej]}))
        if args.out:
            cv2.imwrite(os.path.join(args.out, os.path.basename(path)), draw(img, dets, rej))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate(m, cfg, dataset, every=10, offset=0, exclude=(), negatives=(), only_item=None, rows_out=None):
    cat = {c["item_id"]: c["category"] for c in cfg["classes"]}
    rows = list(csv.DictReader(open(os.path.join(dataset, "manifest.csv"), encoding="utf-8")))
    rows = [r for r in rows[offset::every] if only_item in (None, r["item_id"])]
    out = collections.Counter()
    by_light = collections.defaultdict(collections.Counter)
    by_item = collections.defaultdict(collections.Counter)
    reasons, confusion = collections.Counter(), collections.Counter()
    ms, ious, cerr = [], [], []
    for r in rows:
        img = cv2.imread(os.path.join(dataset, r["relative_path"]))
        rej = []
        dets = m.detect(img, rejected=rej)
        ms.append((dets or rej)[0]["infer_ms"])
        unknown_gt = r["item_id"] in exclude
        if not dets:
            res = "reject_ok" if unknown_gt else "reject"
            reasons[rej[0]["reason"]] += 1
        else:
            d = dets[0]
            confusion[(r["item_id"], d["item_id"])] += 1
            if unknown_gt:
                res = "false_accept"
            elif d["item_id"] == r["item_id"]:
                res = "correct"
                gt = [float(v) for v in r["bbox_xyxy_px"].split()]
                ious.append(iou(gt, d["bbox_xyxy_px"]))
                cerr.append(np.hypot(d["center_px"][0] - (gt[0] + gt[2]) / 2,
                                     d["center_px"][1] - (gt[1] + gt[3]) / 2))
            else:
                res = "wrong_category_ok" if cat[d["item_id"]] == r["category_id"] else "wrong"
        out[res] += 1
        if rows_out is not None:
            d = (dets or rej)[0]
            rows_out.append({"image_id": r["image_id"], "item_gt": r["item_id"], "lighting": r["lighting"],
                             "result": res, "pred_item": dets[0]["item_id"] if dets else "",
                             "reason": "" if dets else d.get("reason"), "ncc": d.get("ncc"),
                             "ncc_margin": d.get("ncc_margin"), "inliers": d.get("inliers"),
                             "infer_ms": d["infer_ms"]})
        by_light[r["lighting"]][res] += 1
        by_item[r["item_id"]][res] += 1
    neg = collections.Counter()
    for folder in negatives:
        for path in list_images(folder):
            img = cv2.imread(path)
            if img is None:
                continue
            dets = m.detect(img, rejected=[])
            neg["false_accept" if dets else "reject_ok"] += 1
    known = sum(v for k, v in out.items() if k in ("correct", "wrong", "wrong_category_ok", "reject"))
    accepted = out["correct"] + out["wrong"] + out["wrong_category_ok"]
    return {
        "data_kind": "synthetic (same artwork as templates; NOT JetArm camera accuracy)",
        "dataset": dataset, "every": every, "offset": offset, "excluded_items": list(exclude),
        "only_item": only_item,
        "params": m.p, "images": len(rows), "counts": dict(out),
        "item_accuracy_known": round(out["correct"] / float(known), 4) if known else None,
        "item_precision_accepted": round(out["correct"] / float(accepted), 4) if accepted else None,
        "category_accuracy_known": round((out["correct"] + out["wrong_category_ok"]) / float(known), 4)
        if known else None,
        "reject_reasons": dict(reasons),
        "by_lighting": {k: dict(v) for k, v in sorted(by_light.items())},
        "by_item": {k: dict(v) for k, v in sorted(by_item.items())},
        "confusion_errors": {"%s->%s" % k: v for k, v in confusion.items() if k[0] != k[1]},
        "bbox_iou_mean": round(float(np.mean(ious)), 3) if ious else None,
        "center_err_px_p95": round(float(np.percentile(cerr, 95)), 2) if cerr else None,
        "infer_ms_p50": round(float(np.percentile(ms, 50)), 1) if ms else None,
        "infer_ms_p95": round(float(np.percentile(ms, 95)), 1) if ms else None,
        "negatives": dict(neg),
    }


def cmd_eval(args):
    m, cfg = build_matcher(args.config, args.sheet, exclude=args.exclude_item)
    rows = [] if args.csv else None
    rep = evaluate(m, cfg, args.dataset, args.every, args.offset, args.exclude_item, args.negatives,
                   args.only_item, rows)
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["image_id"])
            w.writeheader()
            w.writerows(rows)
    rep["host_note"] = "laptop timing; Jetson Nano latency not measured"
    text = json.dumps(rep, indent=2)
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/waste_items.json")
    ap.add_argument("--sheet", help="reference sheet path (default from config)")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--source", required=True)
    r.add_argument("--workspace", help="workspace JSON (ROI + exclusions) from live_vision.py roi")
    r.add_argument("--out", help="folder for overlay images")
    e = sub.add_parser("eval")
    e.add_argument("--dataset", required=True)
    e.add_argument("--every", type=int, default=10)
    e.add_argument("--offset", type=int, default=0)
    e.add_argument("--exclude-item", action="append", default=[],
                   help="drop this template; its images must be rejected (unknown test)")
    e.add_argument("--negatives", action="append", default=[], help="folder of images without cards")
    e.add_argument("--only-item", help="evaluate only images of this item_id")
    e.add_argument("--csv", help="write per-image predictions here")
    e.add_argument("--json", help="write report here")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    else:
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
