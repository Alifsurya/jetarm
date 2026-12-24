"""Synthetic Waste Card dataset: crop official sheet, render, YOLO labels, validate.

Subcommands:
  contact   -> contact sheet of the 12 crops for owner approval
  generate  -> deterministic synthetic images + YOLO labels + manifest + data.yaml
  validate  -> integrity report (+ overlay previews drawn from the label files)

Python 3.6 / OpenCV 3 compatible. Synthetic only; never counts as real camera data.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import zlib

import cv2
import numpy as np

SCENARIOS = ("normal", "dim", "bright", "shadow")
WASTE_CATEGORIES = ("food_waste", "residual_waste", "hazardous_waste", "recyclable_waste")
COLOR_CLASSES = ("color_red", "color_green", "color_blue")
MANIFEST_FIELDS = [
    "image_id", "relative_path", "sha256", "source_kind", "source_id", "session_id",
    "class_id", "item_id", "category_id", "physical_block_id", "lighting", "lighting_method",
    "object_count", "map_id", "transform_seed", "config_sha256", "split", "parent_image_id",
    "bbox_semantics", "bbox_xyxy_px", "annotator", "qc_status",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------- mapping
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    validate_mapping(cfg)
    return cfg


def validate_mapping(cfg):
    """Fail closed: 12 unique ids 0..11, unique names, 4 groups x 3, 7 unique drop zones."""
    classes = cfg.get("classes", [])
    ids = [c.get("id") for c in classes]
    if sorted(ids) != list(range(12)) or ids != sorted(ids):
        raise ValueError("class ids must be exactly 0..11 in order, got %s" % ids)
    names = [c.get("item_id") for c in classes]
    if len(set(names)) != 12 or not all(names):
        raise ValueError("item_id must be 12 unique non-empty names")
    for cat in WASTE_CATEGORIES:
        n = sum(1 for c in classes if c.get("category") == cat)
        if n != 3:
            raise ValueError("category %s must have 3 items, has %d" % (cat, n))
    extra = set(c.get("category") for c in classes) - set(WASTE_CATEGORIES)
    if extra:
        raise ValueError("unknown categories: %s" % sorted(extra))
    zones = cfg.get("drop_zones", {})
    if set(zones) != set(WASTE_CATEGORIES + COLOR_CLASSES) or len(set(zones.values())) != 7:
        raise ValueError("drop_zones must map 3 colors + 4 waste groups to 7 unique zones")
    for c in classes:
        crop = c.get("crop")
        if not (isinstance(crop, list) and len(crop) == 4 and crop[2] > 0 and crop[3] > 0):
            raise ValueError("invalid crop for %s" % c.get("item_id"))
    if cfg.get("bbox_semantics") not in ("card_face", "block_extent"):
        raise ValueError("bbox_semantics must be card_face or block_extent")
    return True


def data_yaml_text(cfg, dataset_path="."):
    lines = [
        "# Generated from config/waste_items.json. bbox_semantics: %s" % cfg["bbox_semantics"],
        "# val/test must be REAL camera data (empty until Step 01B).",
        "path: %s" % dataset_path,
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "nc: %d" % len(cfg["classes"]),
        "names:",
    ]
    lines += ["  %d: %s" % (c["id"], c["item_id"]) for c in cfg["classes"]]
    return "\n".join(lines) + "\n"


def parse_data_yaml_names(text):
    """Minimal reader for the data.yaml format written above."""
    nc, names, in_names = None, {}, False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.startswith("nc:"):
            nc = int(line.split(":", 1)[1])
        elif line.startswith("names:"):
            in_names = True
        elif in_names and line.startswith("  ") and ":" in line:
            k, v = line.strip().split(":", 1)
            names[int(k)] = v.strip()
        else:
            in_names = False
    return nc, names


# ---------------------------------------------------------------- geometry
def bbox_from_points(pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return (float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()))


def transform_points(H, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64)).reshape(-1, 2)


def yolo_line(class_id, box, W, H):
    """box = (x1, y1, x2, y2) in px of the final image. Rejects, never clamps."""
    x1, y1, x2, y2 = box
    if not (0 <= class_id <= 11):
        raise ValueError("class_id out of range")
    if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
        raise ValueError("bbox outside image or empty: %s" % (box,))
    cx, cy = (x1 + x2) / (2.0 * W), (y1 + y2) / (2.0 * H)
    w, h = (x2 - x1) / float(W), (y2 - y1) / float(H)
    return "%d %.6f %.6f %.6f %.6f" % (class_id, cx, cy, w, h)


def parse_yolo_line(line):
    """Return (cls, cx, cy, w, h) or raise ValueError if the label is invalid."""
    parts = line.split()
    if len(parts) != 5:
        raise ValueError("need 5 fields")
    if not parts[0].isdigit():
        raise ValueError("class must be a non-negative integer")
    cls = int(parts[0])
    cx, cy, w, h = [float(p) for p in parts[1:]]
    if not 0 <= cls <= 11:
        raise ValueError("class out of range")
    if w <= 0 or h <= 0:
        raise ValueError("non-positive size")
    eps = 1e-6
    if cx - w / 2 < -eps or cy - h / 2 < -eps or cx + w / 2 > 1 + eps or cy + h / 2 > 1 + eps:
        raise ValueError("bbox outside [0,1]")
    return cls, cx, cy, w, h


def group_split(groups, ratios=(0.6, 0.2, 0.2), seed=0):
    """Assign whole groups (e.g. capture sessions) to train/val/test; never splits a group."""
    if abs(sum(ratios) - 1.0) > 1e-6 or min(ratios) < 0:
        raise ValueError("ratios must be non-negative and sum to 1")
    uniq = sorted(set(groups))
    order = np.random.RandomState(seed).permutation(len(uniq))
    n = len(uniq)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    out = {}
    for rank, idx in enumerate(order):
        out[uniq[idx]] = "train" if rank < n_train else ("val" if rank < n_train + n_val else "test")
    return out


# ---------------------------------------------------------------- rendering
def crop_cards(sheet, cfg):
    h, w = sheet.shape[:2]
    side = cfg["render"]["card_norm_px"]
    cards = {}
    for c in cfg["classes"]:
        x, y, cw, ch = c["crop"]
        if x < 0 or y < 0 or x + cw > w or y + ch > h:
            raise ValueError("crop for %s outside sheet" % c["item_id"])
        # Normalize to one square size so cell-size differences on the sheet are no class cue.
        cards[c["item_id"]] = cv2.resize(sheet[y:y + ch, x:x + cw], (side, side),
                                         interpolation=cv2.INTER_AREA)
    return cards


def scenario_plan(per_item, ratio):
    total = sum(ratio[s] for s in SCENARIOS)
    counts = [per_item * ratio[s] // total for s in SCENARIOS]
    for i in range(per_item - sum(counts)):
        counts[i % len(counts)] += 1
    plan = []
    for s, n in zip(SCENARIOS, counts):
        plan += [s] * n
    return plan


def image_seed(base_seed, item_id, idx):
    return (zlib.crc32(("%d|%s|%d" % (base_seed, item_id, idx)).encode()) & 0x7FFFFFFF)


def make_background(rng, size):
    base = rng.uniform(110, 210) + rng.uniform(-12, 12, 3)  # near-neutral stand-in surface
    gy, gx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    grad = (rng.uniform(-25, 25) * gx + rng.uniform(-25, 25) * gy)[..., None]
    tex = cv2.GaussianBlur(rng.normal(0, 12, (size, size)).astype(np.float32), (0, 0), 3)[..., None]
    bg = base[None, None, :] + grad + tex
    return np.clip(bg, 0, 255).astype(np.float32)


def apply_lighting(img, scenario, rng, near=None):
    f = img.astype(np.float32) / 255.0
    if scenario == "normal":
        gain, gamma = rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)
    elif scenario == "dim":
        gain, gamma = rng.uniform(0.35, 0.6), rng.uniform(1.1, 1.5)
    elif scenario == "bright":
        gain, gamma = rng.uniform(1.15, 1.4), rng.uniform(0.75, 0.95)
    elif scenario == "shadow":
        gain, gamma = rng.uniform(0.9, 1.1), 1.0
    else:
        raise ValueError("unknown scenario %s" % scenario)
    f = np.clip(f * gain, 0, 1) ** gamma
    contrast = rng.uniform(0.85, 1.15)
    f = np.clip((f - 0.5) * contrast + 0.5, 0, 1)
    if scenario == "shadow":  # soft local shadow band crossing the scene
        size = f.shape[0]
        mask = np.zeros(f.shape[:2], np.float32)
        c = np.asarray(near if near is not None else (size / 2.0, size / 2.0))
        c = c + rng.uniform(-0.15, 0.15, 2) * size  # band passes near the card
        d = np.array([np.cos(rng.uniform(0, np.pi)), np.sin(rng.uniform(0, np.pi))]) * size
        cv2.line(mask, tuple(int(v) for v in c - d), tuple(int(v) for v in c + d), 1.0,
                 int(rng.uniform(0.12, 0.3) * size))
        mask = cv2.GaussianBlur(mask, (0, 0), size * 0.06)[..., None]
        f = f * (1 - mask * rng.uniform(0.35, 0.55))
    sigma = rng.uniform(0.005, 0.02) if scenario != "dim" else rng.uniform(0.015, 0.035)
    f = f + rng.normal(0, sigma, f.shape)
    out = np.clip(f * 255, 0, 255).astype(np.uint8)
    if rng.uniform() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def render_sample(card, scenario, seed, render):
    """Return (image uint8 SxSx3, bbox xyxy px, homography) or (None, None, reason)."""
    rng = np.random.RandomState(seed)
    S = render["image_size"]
    side = card.shape[0]
    src = np.float32([[0, 0], [side, 0], [side, side], [0, side]])
    target = rng.uniform(*render["card_side_px"])
    ang = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(ang), np.sin(ang)
    half = target / 2.0
    base = np.float32([[-half, -half], [half, -half], [half, half], [-half, half]])
    rot = base.dot(np.float32([[c, s], [-s, c]]))
    rot += rng.uniform(-1, 1, rot.shape) * render["perspective_jitter"] * target
    m = render["margin_px"]
    lo, hi = -rot.min(axis=0) + m, S - rot.max(axis=0) - m
    if np.any(hi <= lo):
        return None, None, "card too large for frame"
    dst = (rot + rng.uniform(lo, hi)).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    box = bbox_from_points(transform_points(H, src))
    if min(box[2] - box[0], box[3] - box[1]) < render["min_bbox_px"]:
        return None, None, "bbox too small"

    canvas = make_background(rng, S)
    card_w = cv2.warpPerspective(card, H, (S, S), flags=cv2.INTER_LINEAR).astype(np.float32)
    alpha = cv2.warpPerspective(np.ones((side, side), np.float32), H, (S, S),
                                flags=cv2.INTER_LINEAR)[..., None]
    # soft contact shadow so the card edge is not a hard compositing seam
    off = rng.uniform(-4, 4, 2)
    sh = cv2.warpAffine(alpha[..., 0], np.float32([[1, 0, off[0]], [0, 1, off[1]]]), (S, S))
    sh = cv2.GaussianBlur(sh, (0, 0), 3)[..., None] * rng.uniform(0.15, 0.35)
    canvas = canvas * (1 - sh)
    canvas = canvas * (1 - alpha) + card_w * alpha
    img = apply_lighting(np.clip(canvas, 0, 255).astype(np.uint8), scenario, rng,
                         near=((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0))
    return img, box, H


# ---------------------------------------------------------------- commands
def write_contact_sheet(cards, cfg, path):
    tiles = []
    for c in cfg["classes"]:
        t = cv2.copyMakeBorder(cards[c["item_id"]], 0, 28, 0, 0, cv2.BORDER_CONSTANT,
                               value=(255, 255, 255))
        cv2.putText(t, "%d %s" % (c["id"], c["item_id"][:18]), (2, t.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1)
        cv2.putText(t, c["category"], (2, t.shape[0] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 160), 1)
        tiles.append(cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(90, 90, 90)))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, 12, 6)]
    cv2.imwrite(path, np.vstack(rows))


def load_sheet(path, cfg, allow_hash_mismatch=False):
    if not os.path.isfile(path):
        raise SystemExit("reference sheet not found: %s (see docs/waste_dataset.md)" % path)
    digest = sha256_file(path)
    if digest != cfg["source"]["sha256"] and not allow_hash_mismatch:
        raise SystemExit("sheet sha256 %s != config %s" % (digest, cfg["source"]["sha256"]))
    sheet = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if sheet is None:
        raise SystemExit("cannot decode sheet: %s" % path)
    return flatten_alpha(sheet), digest


def flatten_alpha(img, bg=255):
    """The vendor webp stores card text via alpha; IMREAD_COLOR would turn it black."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 3:
        return img
    a = img[..., 3:].astype(np.float32) / 255.0
    return np.clip(img[..., :3] * a + bg * (1 - a), 0, 255).astype(np.uint8)


def cmd_contact(args):
    cfg = load_config(args.config)
    sheet, _ = load_sheet(args.sheet or cfg["source"]["default_path"], cfg)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_contact_sheet(crop_cards(sheet, cfg), cfg, args.out)
    print("contact sheet: %s" % args.out)


def generate(cfg, sheet, sheet_sha, out_dir, per_item, seed, config_sha, session_id):
    render = cfg["render"]
    cards = crop_cards(sheet, cfg)
    img_dir = os.path.join(out_dir, "images", "train")
    lbl_dir = os.path.join(out_dir, "labels", "train")
    for d in (img_dir, lbl_dir, os.path.join(out_dir, "previews")):
        os.makedirs(d, exist_ok=True)
    if os.listdir(img_dir) or os.listdir(lbl_dir):
        raise SystemExit("output not empty, refusing to overwrite: %s" % out_dir)
    plan = scenario_plan(per_item, render["scenario_ratio"])
    rows, skipped = [], []
    for c in cfg["classes"]:
        made, attempt = 0, 0
        while made < len(plan):
            if attempt > 20 * len(plan):
                raise SystemExit("too many rejected samples for %s" % c["item_id"])
            scenario = plan[made]
            s = image_seed(seed, c["item_id"], attempt)
            attempt += 1
            img, box, info = render_sample(cards[c["item_id"]], scenario, s, render)
            if img is None:
                skipped.append({"item_id": c["item_id"], "seed": s, "reason": info})
                continue
            stem = "syn_%02d_%s_%s_%04d" % (c["id"], c["item_id"], scenario, made)
            ipath = os.path.join(img_dir, stem + ".jpg")
            cv2.imwrite(ipath, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
                f.write(yolo_line(c["id"], box, img.shape[1], img.shape[0]) + "\n")
            rows.append({
                "image_id": stem, "relative_path": "images/train/%s.jpg" % stem,
                "sha256": sha256_file(ipath), "source_kind": "synthetic",
                "source_id": "%s@%s" % (cfg["source"]["source_id"], sheet_sha[:12]),
                "session_id": session_id, "class_id": c["id"], "item_id": c["item_id"],
                "category_id": c["category"], "physical_block_id": "", "lighting": scenario,
                "lighting_method": "synthetic_augmentation_not_lux", "object_count": 1,
                "map_id": render["background"], "transform_seed": s,
                "config_sha256": config_sha, "split": "train",
                "parent_image_id": "crop_%02d_%s" % (c["id"], c["item_id"]),
                "bbox_semantics": cfg["bbox_semantics"],
                "bbox_xyxy_px": "%.1f %.1f %.1f %.1f" % box,
                "annotator": "generator_auto", "qc_status": "pending_owner_review",
            })
            made += 1
    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "data.yaml"), "w") as f:
        f.write(data_yaml_text(cfg))
    write_contact_sheet(cards, cfg, os.path.join(out_dir, "previews", "crops_contact_sheet.jpg"))
    run = {"per_item": per_item, "seed": seed, "session_id": session_id, "images": len(rows),
           "skipped": skipped, "sheet_sha256": sheet_sha, "config_sha256": config_sha,
           "scenario_plan": {s: plan.count(s) for s in SCENARIOS}}
    with open(os.path.join(out_dir, "generation.json"), "w") as f:
        json.dump(run, f, indent=2)
    return run


def cmd_generate(args):
    cfg = load_config(args.config)
    if cfg["source"].get("crop_status") != "APPROVED" and not args.pilot:
        raise SystemExit("crops not approved by owner; only --pilot generation allowed")
    if args.pilot and not 1 <= args.per_item <= 24:
        raise SystemExit("--pilot requires --per-item 1..24")
    sheet, digest = load_sheet(args.sheet or cfg["source"]["default_path"], cfg)
    session = args.session or ("synthetic_pilot_s%d" % args.seed if args.pilot
                               else "synthetic_full_s%d" % args.seed)
    run = generate(cfg, sheet, digest, args.out, args.per_item, args.seed,
                   sha256_file(args.config), session)
    print("generated %d images (%d rejected samples) -> %s"
          % (run["images"], len(run["skipped"]), args.out))


def dhash(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten()).tobytes()


def hamming(a, b):
    return int(np.unpackbits(np.frombuffer(a, np.uint8) ^ np.frombuffer(b, np.uint8)).sum())


def validate_dataset(out_dir, cfg, near_dup_bits=8):
    errors, counts = [], {}
    nc, names = parse_data_yaml_names(read_text(os.path.join(out_dir, "data.yaml")))
    expected = {c["id"]: c["item_id"] for c in cfg["classes"]}
    if nc != 12 or names != expected:
        errors.append("data.yaml nc/names do not match config")
    with open(os.path.join(out_dir, "manifest.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    seen, shas, hashes, split_sessions, sems = set(), {}, [], {}, set()
    for r in rows:
        stem, split = r["image_id"], r["split"]
        if stem in seen:
            errors.append("duplicate stem %s" % stem)
        seen.add(stem)
        sems.add(r["bbox_semantics"])
        split_sessions.setdefault(split, set()).add(r["session_id"])
        ipath = os.path.join(out_dir, r["relative_path"])
        img = cv2.imread(ipath)
        if img is None:
            errors.append("unreadable %s" % r["relative_path"])
            continue
        if img.shape[:2] != (cfg["render"]["image_size"],) * 2:
            errors.append("wrong size %s %s" % (stem, img.shape))
        sha = sha256_file(ipath)
        if sha != r["sha256"]:
            errors.append("sha mismatch %s" % stem)
        if sha in shas:
            errors.append("exact duplicate %s == %s" % (stem, shas[sha]))
        shas[sha] = stem
        hashes.append((r["item_id"], stem, dhash(img)))
        lpath = os.path.join(out_dir, "labels", split, stem + ".txt")
        if not os.path.isfile(lpath):
            errors.append("missing label %s" % stem)
            continue
        lines = [l for l in read_text(lpath).splitlines() if l.strip()]
        if len(lines) != int(r["object_count"]):
            errors.append("label count %s: %d != %s" % (stem, len(lines), r["object_count"]))
        for line in lines:
            try:
                cls = parse_yolo_line(line)[0]
            except ValueError as e:
                errors.append("bad label %s: %s" % (stem, e))
                continue
            if cls != int(r["class_id"]) or expected.get(cls) != r["item_id"]:
                errors.append("class mismatch %s" % stem)
        key = (split, r["item_id"], r["lighting"], r["source_kind"])
        counts[key] = counts.get(key, 0) + 1
    for split in ("train", "val", "test"):
        ldir = os.path.join(out_dir, "labels", split)
        if os.path.isdir(ldir):
            for name in os.listdir(ldir):
                if os.path.splitext(name)[0] not in seen:
                    errors.append("orphan label %s/%s" % (split, name))
    if len(sems) > 1:
        errors.append("mixed bbox_semantics %s" % sorted(sems))
    splits = list(split_sessions)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            both = split_sessions[splits[i]] & split_sessions[splits[j]]
            if both:
                errors.append("session overlap %s/%s: %s" % (splits[i], splits[j], sorted(both)))
    near = []  # compared within the same item only (cross-item near-dups are not expected)
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if hashes[i][0] == hashes[j][0] and hamming(hashes[i][2], hashes[j][2]) <= near_dup_bits:
                near.append([hashes[i][1], hashes[j][1]])
    per_item = {}
    for (split, item, light, kind), n in counts.items():
        per_item.setdefault(item, {}).setdefault(light, 0)
        per_item[item][light] += n
    return {"ok": not errors, "errors": errors, "images": len(rows),
            "bbox_semantics": sorted(sems), "per_item_lighting": per_item,
            "splits": {s: sorted(v) for s, v in split_sessions.items()},
            "near_dup_dhash_bits": near_dup_bits, "near_duplicates": near,
            "note": "synthetic from one vendor sheet: training/sanity only, not independent test"}


def write_overlays(out_dir, cfg, cols=6, tile=200):
    """Per-item grid of every image with the box re-read from its label file."""
    with open(os.path.join(out_dir, "manifest.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    names = {c["id"]: c["item_id"] for c in cfg["classes"]}
    prev = os.path.join(out_dir, "previews")
    os.makedirs(prev, exist_ok=True)
    paths = []
    for c in cfg["classes"]:
        tiles = []
        for r in [r for r in rows if r["item_id"] == c["item_id"]]:
            img = cv2.imread(os.path.join(out_dir, r["relative_path"]))
            H, W = img.shape[:2]
            lpath = os.path.join(out_dir, "labels", r["split"], r["image_id"] + ".txt")
            for line in read_text(lpath).splitlines():
                cls, cx, cy, w, h = parse_yolo_line(line)
                p1 = (int((cx - w / 2) * W), int((cy - h / 2) * H))
                p2 = (int((cx + w / 2) * W), int((cy + h / 2) * H))
                cv2.rectangle(img, p1, p2, (0, 255, 255), 3)
                cv2.putText(img, "%d %s" % (cls, names[cls]), (p1[0], max(p1[1] - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            t = cv2.resize(img, (tile, tile), interpolation=cv2.INTER_AREA)
            cv2.putText(t, r["lighting"], (4, tile - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 2)
            tiles.append(t)
        while len(tiles) % cols:
            tiles.append(np.zeros((tile, tile, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        p = os.path.join(prev, "overlay_%02d_%s.jpg" % (c["id"], c["item_id"]))
        cv2.imwrite(p, grid)
        paths.append(p)
    return paths


def cmd_validate(args):
    cfg = load_config(args.config)
    report = validate_dataset(args.dataset, cfg)
    with open(os.path.join(args.dataset, "integrity_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    if args.overlays:
        write_overlays(args.dataset, cfg)
    print("images=%d ok=%s errors=%d near_dup=%d" % (
        report["images"], report["ok"], len(report["errors"]), len(report["near_duplicates"])))
    for e in report["errors"][:20]:
        print("  ERROR", e)
    return 0 if report["ok"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="config/waste_items.json")
    sub = p.add_subparsers(dest="cmd")
    c = sub.add_parser("contact")
    c.add_argument("--sheet")
    c.add_argument("--out", default="waste_dataset_pilot/previews/crops_contact_sheet.jpg")
    g = sub.add_parser("generate")
    g.add_argument("--sheet")
    g.add_argument("--out", required=True)
    g.add_argument("--per-item", type=int, default=12)
    g.add_argument("--seed", type=int, default=20261224)
    g.add_argument("--session")
    g.add_argument("--pilot", action="store_true")
    v = sub.add_parser("validate")
    v.add_argument("--dataset", required=True)
    v.add_argument("--overlays", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "contact":
        return cmd_contact(args)
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "validate":
        return cmd_validate(args)
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main() or 0)
