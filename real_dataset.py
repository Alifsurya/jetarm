"""Real camera dataset (Step 01B): register legacy photos, audit counts, build YOLO split.

Subcommands:
  register-legacy -> add pre-01B color photos (merah/hijau/biru) to manifest.csv, files untouched
  status          -> check manifest vs files/labels, counts per item/lighting and shortage vs target
  classes         -> classes.txt in YOLO id order for LabelImg
  build           -> approved waste + empty frames -> letterbox 640, session-grouped split, validate

Annotations: one YOLO txt per frame at <dataset>/labels/<image_id>.txt, normalized to the
original frame, class ids from config/waste_items.json. Empty file = no waste object.
Python 3.6 / OpenCV 3 compatible. Never creates camera images.
"""
import argparse
import csv
import json
import os
import re
import sys

import cv2
import numpy as np

import waste_dataset as wd
from capture_dataset import CAPTURE_FIELDS, COLOR_FOLDERS, KINDS, LIGHTING, append_manifest

LEGACY_FOLDERS = {v: k for k, v in COLOR_FOLDERS.items()}  # merah -> color_red
QC = ("pending_review", "pending_audit", "approved", "rejected")
TARGETS = {"waste_per_item_lighting": 25, "color_per_label": 100, "mixed": 200, "negative": 100}
IMG_EXT = (".jpg", ".jpeg", ".png")


def read_manifest(dataset):
    path = os.path.join(dataset, "manifest.csv")
    if not os.path.isfile(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def label_path(dataset, image_id):
    return os.path.join(dataset, "labels", image_id + ".txt")


def read_labels(path):
    return [l for l in wd.read_text(path).splitlines() if l.strip()]


# ---------------------------------------------------------------- legacy
def register_legacy(dataset):
    """Append rows for legacy color photos not yet in the manifest. Returns rows added."""
    known = set(r["relative_path"] for r in read_manifest(dataset))
    added = []
    for folder, label in sorted(LEGACY_FOLDERS.items()):
        d = os.path.join(dataset, folder)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            rel = folder + "/" + name
            if rel in known or not name.lower().endswith(IMG_EXT):
                continue
            img = cv2.imread(os.path.join(d, name))
            if img is None:
                raise ValueError("unreadable legacy file %s" % rel)
            m = re.search(r"_(\d{8})_(\d{6})", name)
            stamp = "%s-%s-%sT%s:%s:%s" % (m.group(1)[:4], m.group(1)[4:6], m.group(1)[6:],
                                            m.group(2)[:2], m.group(2)[2:4], m.group(2)[4:]) if m else ""
            row = {k: "" for k in CAPTURE_FIELDS}
            row.update({
                "image_id": "legacy_" + os.path.splitext(name)[0], "relative_path": rel,
                "sha256": wd.sha256_file(os.path.join(d, name)), "source_kind": "real_camera",
                "scene_type": "color", "label": label, "category_id": label,
                "session_id": "legacy_" + (m.group(1) if m else "undated"), "captured_at": stamp,
                "lighting": "unknown", "lighting_method": "unrecorded", "camera_id": "unrecorded",
                "camera_pose_id": "unrecorded", "map_id": "unrecorded",
                "width": img.shape[1], "height": img.shape[0], "operator": "unrecorded",
                "qc_status": "pending_audit",
                "notes": "registered from pre-01B folder; pose/lighting/camera not recorded",
            })
            append_manifest(os.path.join(dataset, "manifest.csv"), row)
            added.append(row)
    return added


# ---------------------------------------------------------------- status
def capture_status(dataset, cfg):
    items = {c["item_id"]: c["category"] for c in cfg["classes"]}
    rows = read_manifest(dataset)
    errors, ids, paths = [], set(), set()
    waste = {i: {"normal": 0, "dim": 0} for i in items}
    sessions = {i: set() for i in items}
    color = {c: 0 for c in COLOR_FOLDERS}
    scenes = {k: 0 for k in KINDS}
    annotated, rejected, approved = 0, 0, 0
    for r in rows:
        iid, rel = r["image_id"], r["relative_path"]
        if iid in ids or rel in paths:
            errors.append("duplicate image_id/path %s" % iid)
        ids.add(iid)
        paths.add(rel)
        legacy = r["qc_status"] == "pending_audit" and r["lighting"] == "unknown"
        if r["source_kind"] != "real_camera":
            errors.append("%s: source_kind must be real_camera" % iid)
        if r["scene_type"] not in KINDS:
            errors.append("%s: bad scene_type %s" % (iid, r["scene_type"]))
            continue
        if r["scene_type"] == "waste" and r["label"] not in items:
            errors.append("%s: unknown waste item %s" % (iid, r["label"]))
        if r["scene_type"] == "color" and r["label"] not in COLOR_FOLDERS:
            errors.append("%s: unknown color %s" % (iid, r["label"]))
        if r["lighting"] not in LIGHTING and not legacy:
            errors.append("%s: lighting must be normal/dim" % iid)
        if r["qc_status"] not in QC:
            errors.append("%s: bad qc_status %s" % (iid, r["qc_status"]))
        path = os.path.join(dataset, rel)
        if not os.path.isfile(path):
            errors.append("%s: missing file %s" % (iid, rel))
            continue
        if wd.sha256_file(path) != r["sha256"]:
            errors.append("%s: sha256 mismatch (raw file changed?)" % iid)
        if r["scene_type"] != "color" and os.path.isfile(label_path(dataset, iid)):
            annotated += 1
        if r["qc_status"] == "rejected":
            rejected += 1
            continue
        approved += r["qc_status"] == "approved"
        scenes[r["scene_type"]] += 1
        if r["scene_type"] == "waste" and r["label"] in items and r["lighting"] in LIGHTING:
            waste[r["label"]][r["lighting"]] += 1
            sessions[r["label"]].add(r["session_id"])
        elif r["scene_type"] == "color" and r["label"] in color:
            color[r["label"]] += 1
    on_disk = set()
    for base, _, files in os.walk(dataset):
        if os.path.relpath(base, dataset).split(os.sep)[0] == "labels":
            continue
        for name in files:
            if name.lower().endswith(IMG_EXT):
                on_disk.add(os.path.relpath(os.path.join(base, name), dataset).replace(os.sep, "/"))
    unregistered = sorted(on_disk - paths)
    t = TARGETS["waste_per_item_lighting"]
    shortage = {
        "waste": {i: {l: max(0, t - n) for l, n in v.items()} for i, v in waste.items()},
        "color": {c: max(0, TARGETS["color_per_label"] - n) for c, n in color.items()},
        "mixed": max(0, TARGETS["mixed"] - scenes["mixed"]),
        "negative": max(0, TARGETS["negative"] - scenes["empty"] - scenes["unknown"]),
    }
    return {
        "ok": not errors, "errors": errors, "rows": len(rows), "approved": approved,
        "rejected": rejected, "annotated_non_color": annotated, "scenes": scenes,
        "waste_per_item_lighting": waste,
        "waste_sessions_per_item": {i: len(s) for i, s in sessions.items()},
        "color_per_label": color, "unregistered_files": unregistered,
        "shortage_vs_target": shortage, "targets": TARGETS,
        "note": "counts exclude rejected rows; legacy color rows are pending_audit, not verified",
    }


# ---------------------------------------------------------------- build
def letterbox(img, size):
    h, w = img.shape[:2]
    s = min(size / float(w), size / float(h))
    nw, nh = int(round(w * s)), int(round(h * s))
    px, py = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, s, px, py


def letterbox_box(label, w0, h0, s, px, py):
    """YOLO label normalized to the original frame -> (x1, y1, x2, y2) px in the letterbox."""
    _, cx, cy, w, h = label
    return ((cx - w / 2) * w0 * s + px, (cy - h / 2) * h0 * s + py,
            (cx + w / 2) * w0 * s + px, (cy + h / 2) * h0 * s + py)


def build(dataset, out, cfg, config_sha, bbox_semantics, annotator, seed=0, splits=None):
    """Returns (report, errors). Nothing is written when label checks fail."""
    if os.path.isdir(out) and os.listdir(out):
        return None, ["output %s is not empty; refusing to overwrite" % out]
    if bbox_semantics not in ("card_face", "block_extent"):
        return None, ["bbox_semantics must be card_face or block_extent"]
    names = {c["item_id"]: c["id"] for c in cfg["classes"]}
    cats = {c["item_id"]: c["category"] for c in cfg["classes"]}
    rows = [r for r in read_manifest(dataset)
            if r["qc_status"] == "approved" and r["scene_type"] in ("waste", "empty")]
    if not rows:
        return None, ["no approved waste/empty rows in manifest (qc_status=approved)"]
    errors, plan = [], []
    for r in rows:
        lp = label_path(dataset, r["image_id"])
        if not os.path.isfile(lp):
            errors.append("%s: missing label file" % r["image_id"])
            continue
        try:
            labels = [wd.parse_yolo_line(l) for l in read_labels(lp)]
        except ValueError as e:
            errors.append("%s: bad label: %s" % (r["image_id"], e))
            continue
        if r["scene_type"] == "waste":
            if len(labels) != 1 or labels[0][0] != names.get(r["label"]):
                errors.append("%s: waste frame needs exactly 1 label of class %s" % (
                    r["image_id"], names.get(r["label"])))
                continue
        elif labels:
            errors.append("%s: empty scene must have an empty label file" % r["image_id"])
            continue
        plan.append((r, labels))
    if splits is None:
        splits = wd.group_split([r["session_id"] for r, _ in plan], seed=seed)
    missing = sorted(set(r["session_id"] for r, _ in plan) - set(splits))
    if missing:
        errors.append("sessions without split assignment: %s" % missing)
    if errors:
        return None, errors
    size = cfg["render"]["image_size"]
    for s in ("train", "val", "test"):
        os.makedirs(os.path.join(out, "images", s), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", s), exist_ok=True)
    out_rows = []
    for r, labels in plan:
        split, iid = splits[r["session_id"]], r["image_id"]
        src = os.path.join(dataset, r["relative_path"])
        if wd.sha256_file(src) != r["sha256"]:
            errors.append("%s: sha256 mismatch" % iid)
            continue
        img = cv2.imread(src)
        lb, s, px, py = letterbox(img, size)
        rel = "images/%s/%s.jpg" % (split, iid)
        cv2.imwrite(os.path.join(out, rel), lb, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines, boxes = [], []
        for lab in labels:
            box = letterbox_box(lab, img.shape[1], img.shape[0], s, px, py)
            lines.append(wd.yolo_line(lab[0], box, size, size))
            boxes.append("%d %d %d %d" % tuple(int(round(v)) for v in box))
        with open(os.path.join(out, "labels", split, iid + ".txt"), "w") as f:
            f.write("".join(l + "\n" for l in lines))
        item = r["label"] if r["scene_type"] == "waste" else ""
        out_rows.append({
            "image_id": iid, "relative_path": rel, "sha256": wd.sha256_file(os.path.join(out, rel)),
            "source_kind": "real_camera", "source_id": "dataset_jetarm/" + r["relative_path"],
            "session_id": r["session_id"], "class_id": names.get(item, -1), "item_id": item,
            "category_id": cats.get(item, ""), "physical_block_id": r["block_id"],
            "lighting": r["lighting"], "lighting_method": r["lighting_method"],
            "object_count": len(labels), "map_id": r["map_id"],
            "transform_seed": "letterbox%d" % size, "config_sha256": config_sha, "split": split,
            "parent_image_id": r["sha256"], "bbox_semantics": bbox_semantics,
            "bbox_xyxy_px": ";".join(boxes), "annotator": annotator, "qc_status": "approved",
        })
    with open(os.path.join(out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=wd.MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(out_rows)
    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write(wd.data_yaml_text(cfg, os.path.abspath(out)))
    with open(os.path.join(out, "splits.json"), "w") as f:
        json.dump(splits, f, indent=2, sort_keys=True)
    report = wd.validate_dataset(out, cfg)
    report["errors"] += errors
    report["ok"] = not report["errors"]
    counts = {}
    for r in out_rows:
        key = "%s/%s/%s" % (r["split"], r["item_id"] or "empty", r["lighting"])
        counts[key] = counts.get(key, 0) + 1
    report["split_item_lighting"] = counts
    report["note"] = "real camera frames; split by session_id; independent only if sessions are"
    with open(os.path.join(out, "integrity_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report, report["errors"]


# ---------------------------------------------------------------- cli
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="config/waste_items.json")
    p.add_argument("--dataset", default="dataset_jetarm")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("register-legacy")
    st = sub.add_parser("status")
    st.add_argument("--report", help="write the JSON report to this path")
    c = sub.add_parser("classes")
    c.add_argument("--out", default=None, help="default <dataset>/labels/classes.txt")
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--bbox-semantics", required=True, choices=("card_face", "block_extent"))
    b.add_argument("--annotator", required=True)
    b.add_argument("--seed", type=int, default=20261224)
    b.add_argument("--splits", help="frozen session->split JSON (reuse splits.json)")
    args = p.parse_args(argv)
    cfg = wd.load_config(args.config)
    if args.cmd == "register-legacy":
        added = register_legacy(args.dataset)
        print("registered legacy rows: %d" % len(added))
        return 0
    if args.cmd == "status":
        rep = capture_status(args.dataset, cfg)
        if args.report:
            with open(args.report, "w") as f:
                json.dump(rep, f, indent=2)
        print(json.dumps({k: rep[k] for k in ("ok", "rows", "approved", "rejected", "scenes",
                                              "color_per_label", "annotated_non_color")}))
        print("waste normal/dim per item:", {i: "%d/%d" % (v["normal"], v["dim"])
                                            for i, v in rep["waste_per_item_lighting"].items()})
        print("unregistered files: %d" % len(rep["unregistered_files"]))
        for e in rep["errors"][:20]:
            print("  ERROR", e)
        return 0 if rep["ok"] else 1
    if args.cmd == "classes":
        out = args.out or os.path.join(args.dataset, "labels", "classes.txt")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as f:
            f.write("".join(c["item_id"] + "\n" for c in cfg["classes"]))
        print("wrote", out)
        return 0
    if args.cmd == "build":
        splits = None
        if args.splits:
            with open(args.splits) as f:
                splits = json.load(f)
        rep, errors = build(args.dataset, args.out, cfg, wd.sha256_file(args.config),
                            args.bbox_semantics, args.annotator, args.seed, splits)
        if rep:
            print("images=%d ok=%s splits=%s" % (rep["images"], rep["ok"],
                                                 {k: len(v) for k, v in rep["splits"].items()}))
        for e in errors[:20]:
            print("  ERROR", e)
        return 0 if not errors else 1
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main() or 0)
