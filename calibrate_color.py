"""Kalibrasi ambang LAB Color Block dari piksel beranotasi manusia, lalu evaluasi holdout.

Subcommands:
  sample  -> owner draws a box on the top face of each block (cv2.selectROI); writes YOLO polygon labels
  fit     -> per-color LAB percentile range from labeled pixels; holdout files are never used
  eval    -> holdout metrics: polygon labels (object level) or folder label (image level)
  preview -> overlay + combined mask per image for visual check

Labels: YOLO polygon lines "<class> x1 y1 x2 y2 ..." normalized; --class-map maps class -> color.
No camera, no robot, no training. Thresholds are only valid for the camera/light they came from.
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime

import cv2
import numpy as np

from vision.color_detector import (DEFAULT_PARAMS, annotate, detect_color_blocks, load_profile,
                                   save_profile)

DRAW_BGR = {"merah": [0, 0, 255], "hijau": [0, 255, 0], "biru": [255, 0, 0]}


def parse_class_map(text):
    out = {}
    for part in text.split(","):
        k, v = part.split("=")
        out[int(k)] = v.strip()
    return out


def list_images(path):
    if os.path.isfile(path):
        return [path]
    return sorted(p for ext in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(path, "*." + ext)))


def read_polygons(label_file, w, h, class_map):
    """[(color, int32 Nx2 points)] from a YOLO polygon file; unknown class -> ValueError."""
    out = []
    with open(label_file, "r", encoding="utf-8") as f:
        for line in f:
            v = line.split()
            if not v:
                continue
            cls = int(v[0])
            if cls not in class_map or len(v) < 7 or (len(v) - 1) % 2:
                raise ValueError("%s: bad polygon line (class %s)" % (label_file, v[0]))
            pts = np.array(v[1:], np.float64).reshape(-1, 2) * [w, h]
            out.append((class_map[cls], np.round(pts).astype(np.int32)))
    return out


def label_for(image, labels_dir):
    return os.path.join(labels_dir, os.path.splitext(os.path.basename(image))[0] + ".txt")


def split_holdout(images, every):
    """Deterministic: every n-th sorted file is holdout (n<=0 -> none)."""
    if every <= 0:
        return list(images), []
    fit = [p for i, p in enumerate(images) if i % every != every - 1]
    hold = [p for i, p in enumerate(images) if i % every == every - 1]
    return fit, hold


def fit_ranges(images, labels_dir, class_map, lo=1.0, hi=99.0):
    pix = {}
    for p in images:
        img = cv2.imread(p)
        if img is None:
            raise ValueError("unreadable %s" % p)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        h, w = img.shape[:2]
        for color, pts in read_polygons(label_for(p, labels_dir), w, h, class_map):
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [pts.reshape(-1, 1, 2)], 255)
            pix.setdefault(color, []).append(lab[m > 0])
    colors, stats = {}, {}
    for color in sorted(set(class_map.values())):
        if color not in pix:
            raise ValueError("no labeled pixels for %s" % color)
        a = np.vstack(pix[color])
        colors[color] = {
            "lower": [int(x) for x in np.floor(np.percentile(a, lo, axis=0))],
            "upper": [int(x) for x in np.ceil(np.percentile(a, hi, axis=0))],
            "bgr": DRAW_BGR.get(color, [255, 255, 255]),
        }
        stats[color] = {"pixels": int(len(a)), "median": [int(x) for x in np.median(a, axis=0)]}
    return colors, stats


def eval_polygons(images, labels_dir, class_map, profile):
    """Detection matches a GT polygon of the same color if its center lies inside it."""
    res = {c: {"tp": 0, "fp": 0, "fn": 0} for c in set(class_map.values())}
    wrong = 0
    for p in images:
        img = cv2.imread(p)
        h, w = img.shape[:2]
        gts = read_polygons(label_for(p, labels_dir), w, h, class_map)
        used = [False] * len(gts)
        for d in detect_color_blocks(img, profile["colors"], **profile["params"]):
            hit = None
            for i, (color, pts) in enumerate(gts):
                if not used[i] and cv2.pointPolygonTest(pts.reshape(-1, 1, 2),
                                                        tuple(float(x) for x in d["center_px"]), False) >= 0:
                    hit = i
                    break
            if hit is not None and gts[hit][0] == d["label"]:
                used[hit] = True
                res[d["label"]]["tp"] += 1
            else:
                wrong += hit is not None
                res.setdefault(d["label"], {"tp": 0, "fp": 0, "fn": 0})["fp"] += 1
        for i, (color, _) in enumerate(gts):
            if not used[i]:
                res[color]["fn"] += 1
    return finish(res, {"images": len(images), "wrong_color_on_gt": wrong})


def eval_folders(dataset, folders, profile):
    """Image level: a photo of folder <color> passes if it yields exactly one block of that color."""
    res, per = {}, {}
    for color in folders:
        n = ok = none = other = 0
        for p in list_images(os.path.join(dataset, color)):
            labels = [d["label"] for d in detect_color_blocks(cv2.imread(p), profile["colors"],
                                                             **profile["params"])]
            n += 1
            ok += labels == [color]
            none += not labels
            other += any(l != color for l in labels)
        per[color] = {"images": n, "exactly_one_correct": ok, "no_detection": none,
                      "other_color_detected": other,
                      "image_accuracy": round(ok / float(n), 3) if n else None}
    res["per_color"] = per
    res["note"] = "image-level only: folder label, no bbox ground truth"
    return res


def finish(res, extra):
    for c, r in res.items():
        r["precision"] = round(r["tp"] / float(r["tp"] + r["fp"]), 3) if r["tp"] + r["fp"] else None
        r["recall"] = round(r["tp"] / float(r["tp"] + r["fn"]), 3) if r["tp"] + r["fn"] else None
    extra["per_color"] = res
    extra["note"] = "object level: detection center inside same-color GT polygon"
    return extra


def preview(images, profile, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for p in images:
        img = cv2.imread(p)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        mask = np.zeros(img.shape[:2], np.uint8)
        for c in profile["colors"].values():
            mask |= cv2.inRange(lab, np.array(c["lower"], np.uint8), np.array(c["upper"], np.uint8))
        dets = detect_color_blocks(img, profile["colors"], **profile["params"])
        tile = np.hstack([annotate(img, dets, profile["colors"]), cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        out = os.path.join(out_dir, "preview_" + os.path.splitext(os.path.basename(p))[0] + ".jpg")
        cv2.imwrite(out, tile)
        paths.append(out)
    return paths


def cmd_sample(args):
    cmap = parse_class_map(args.class_map)
    inv = {v: k for k, v in cmap.items()}
    if args.color not in inv:
        raise SystemExit("--color must be one of %s" % sorted(inv))
    os.makedirs(args.labels, exist_ok=True)
    for p in list_images(args.images):
        lf = label_for(p, args.labels)
        if os.path.exists(lf):
            continue  # never overwrite an existing annotation
        img = cv2.imread(p)
        h, w = img.shape[:2]
        x, y, bw, bh = cv2.selectROI("Kotak di sisi atas balok; Enter=simpan, c=lewati", img, False)
        if bw == 0 or bh == 0:
            continue
        pts = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
        with open(lf, "w", encoding="utf-8") as f:
            f.write("%d %s\n" % (inv[args.color], " ".join("%.6f %.6f" % (px / float(w), py / float(h))
                                                         for px, py in pts)))
        print("saved", lf)
    cv2.destroyAllWindows()
    return 0


def cmd_fit(args):
    cmap = parse_class_map(args.class_map)
    images = [p for p in list_images(args.images) if os.path.isfile(label_for(p, args.labels))]
    fit, hold = split_holdout(images, args.holdout_every)
    colors, stats = fit_ranges(fit, args.labels, cmap, args.lo, args.hi)
    profile = {
        "meta": {
            "profile_id": args.profile_id, "status": args.status, "source": args.source,
            "created": datetime.now().isoformat(), "percentiles": [args.lo, args.hi],
            "fit_images": [os.path.basename(p) for p in fit],
            "holdout_images": [os.path.basename(p) for p in hold],
            "pixel_stats": stats, "class_map": {str(k): v for k, v in cmap.items()},
        },
        "params": dict(DEFAULT_PARAMS),
        "colors": colors,
    }
    if os.path.exists(args.out) and not args.force:
        raise SystemExit("%s exists; use --force (a .bak copy is kept)" % args.out)
    backup = save_profile(args.out, profile)
    print("fit=%d holdout=%d -> %s%s" % (len(fit), len(hold), args.out,
                                        " (backup %s)" % backup if backup else ""))
    for c, v in colors.items():
        print("  %s lower=%s upper=%s" % (c, v["lower"], v["upper"]))
    return 0


def cmd_eval(args):
    profile = load_profile(args.profile)
    if args.labels:
        cmap = parse_class_map(args.class_map)
        images = [p for p in list_images(args.images) if os.path.isfile(label_for(p, args.labels))]
        if args.holdout_from:
            hold = set(load_profile(args.holdout_from)["meta"].get("holdout_images", []))
            if not hold:
                raise SystemExit("%s has no holdout_images" % args.holdout_from)
            images = [p for p in images if os.path.basename(p) in hold]
        rep = eval_polygons(images, args.labels, cmap, profile)
    else:
        rep = eval_folders(args.images, args.folders.split(","), profile)
    rep["profile"] = profile["meta"].get("profile_id", args.profile)
    text = json.dumps(rep, indent=2)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("sample")
    s.add_argument("--images", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--color", required=True)
    s.add_argument("--class-map", default="0=biru,1=hijau,2=merah")
    f = sub.add_parser("fit")
    f.add_argument("--images", required=True)
    f.add_argument("--labels", required=True)
    f.add_argument("--class-map", default="0=biru,1=hijau,2=merah")
    f.add_argument("--out", required=True)
    f.add_argument("--profile-id", required=True)
    f.add_argument("--status", required=True, help="mis. EXPLORATORY_PUBLIC atau JETARM_CALIBRATED")
    f.add_argument("--source", required=True, help="kamera/dataset, pencahayaan, sesi")
    f.add_argument("--holdout-every", type=int, default=3)
    f.add_argument("--lo", type=float, default=1.0)
    f.add_argument("--hi", type=float, default=99.0)
    f.add_argument("--force", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--profile", required=True)
    e.add_argument("--images", required=True, help="image dir (with --labels) or dataset root")
    e.add_argument("--labels")
    e.add_argument("--class-map", default="0=biru,1=hijau,2=merah")
    e.add_argument("--holdout-from", help="profile whose meta.holdout_images selects the images")
    e.add_argument("--folders", default="merah,hijau,biru")
    e.add_argument("--report")
    v = sub.add_parser("preview")
    v.add_argument("--profile", required=True)
    v.add_argument("--images", required=True)
    v.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "sample":
        return cmd_sample(args)
    if args.cmd == "fit":
        return cmd_fit(args)
    if args.cmd == "eval":
        return cmd_eval(args)
    if args.cmd == "preview":
        print("wrote %d previews" % len(preview(list_images(args.images), load_profile(args.profile), args.out)))
        return 0
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main() or 0)
