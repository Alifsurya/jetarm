"""Ambil frame kamera mentah untuk dataset JetArm (Step 01B) dan catat provenance di manifest.

Tekan S untuk menyimpan frame asli (tanpa overlay) dan Q/Esc untuk keluar.
Contoh (Jetson):
  python3 capture_dataset.py --camera 0 --camera-id jetarm_cam --kind waste \
      --label banana_peel --block-id block40_a --lighting normal \
      --lighting-note "lampu atas lab nyala" --session s01_normal \
      --pose-id pose01 --map-id map_lab01 --operator alif
Data lama tidak pernah ditimpa; setiap frame menambah satu baris ke manifest.csv.
Jangan menggerakkan robot selama capture.
"""
import argparse
import csv
import hashlib
import json
import os
import re
from datetime import datetime

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
KINDS = ("waste", "color", "mixed", "empty", "unknown")
COLOR_FOLDERS = {"color_red": "merah", "color_green": "hijau", "color_blue": "biru"}
LIGHTING = ("normal", "dim")
CAPTURE_FIELDS = [
    "image_id", "relative_path", "sha256", "source_kind", "scene_type", "label", "category_id",
    "session_id", "captured_at", "lighting", "lighting_method", "lux", "camera_id",
    "camera_pose_id", "map_id", "block_id", "card_id", "width", "height", "operator",
    "qc_status", "notes",
]
SAFE = re.compile(r"[A-Za-z0-9_-]+$")
REQUIRED_FLAGS = (("session_id", "--session"), ("camera_id", "--camera-id"),
                  ("camera_pose_id", "--pose-id"), ("map_id", "--map-id"),
                  ("operator", "--operator"))


def waste_items(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return {c["item_id"]: c["category"] for c in cfg["classes"]}


def check_meta(meta, items):
    """Validate capture metadata; return list of problems (empty = ok)."""
    errs = []
    kind, label = meta.get("scene_type"), meta.get("label", "")
    if kind not in KINDS:
        errs.append("scene_type harus salah satu %s" % (KINDS,))
    elif kind == "waste" and label not in items:
        errs.append("label waste harus item_id dari config (mis. banana_peel)")
    elif kind == "color" and label not in COLOR_FOLDERS:
        errs.append("label color harus color_red, color_green atau color_blue")
    elif kind in ("mixed", "empty", "unknown") and label:
        errs.append("scene %s tidak memakai --label; isi anotasi di labels/" % kind)
    if kind == "waste" and not meta.get("block_id"):
        errs.append("--block-id wajib untuk waste (balok fisik yang ditempeli kartu)")
    if meta.get("lighting") not in LIGHTING:
        errs.append("lighting harus normal atau dim")
    if not meta.get("lux") and not meta.get("notes"):
        errs.append("isi --lux atau --lighting-note (konfigurasi lampu)")
    for key, flag in REQUIRED_FLAGS:
        if not meta.get(key) or not SAFE.match(meta[key]):
            errs.append("%s wajib, hanya huruf/angka/_/-" % flag)
    for key, flag in (("block_id", "--block-id"), ("card_id", "--card-id")):
        if meta.get(key) and not SAFE.match(meta[key]):
            errs.append("%s hanya huruf/angka/_/-" % flag)
    return errs


def folder_for(kind, label):
    if kind == "waste":
        return "waste/" + label
    if kind == "color":
        return COLOR_FOLDERS[label]
    return kind


def append_manifest(path, row):
    new = not os.path.isfile(path)
    if not new:
        with open(path, "r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), None)
        if header != CAPTURE_FIELDS:
            raise ValueError("header manifest berbeda dari CAPTURE_FIELDS: %s" % path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAPTURE_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def save_frame(frame, meta, dataset_dir, items, now=None):
    """Write the untouched frame + one manifest row. Never overwrites. Returns the row."""
    errs = check_meta(meta, items)
    if errs:
        raise ValueError("; ".join(errs))
    now = now or datetime.now()
    kind, label = meta["scene_type"], meta.get("label", "")
    image_id = "%s_%s_%s" % (meta["session_id"], label or kind, now.strftime("%Y%m%d_%H%M%S_%f"))
    rel = "%s/%s.jpg" % (folder_for(kind, label), image_id)
    path = os.path.join(dataset_dir, rel)
    if os.path.exists(path):
        raise ValueError("file sudah ada, tidak ditimpa: %s" % rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise IOError("gagal menyimpan %s" % rel)
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    h, w = frame.shape[:2]
    row = {
        "image_id": image_id, "relative_path": rel, "sha256": sha, "source_kind": "real_camera",
        "scene_type": kind, "label": label,
        "category_id": items.get(label, label if kind == "color" else ""),
        "session_id": meta["session_id"], "captured_at": now.isoformat(),
        "lighting": meta["lighting"],
        "lighting_method": "lux_meter" if meta.get("lux") else "described",
        "lux": meta.get("lux", ""), "camera_id": meta["camera_id"],
        "camera_pose_id": meta["camera_pose_id"], "map_id": meta["map_id"],
        "block_id": meta.get("block_id", ""), "card_id": meta.get("card_id", ""),
        "width": w, "height": h, "operator": meta["operator"],
        "qc_status": "pending_review", "notes": meta.get("notes", ""),
    }
    append_manifest(os.path.join(dataset_dir, "manifest.csv"), row)
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--camera", default="0", help="Indeks kamera (0, 1) atau path/pipeline")
    p.add_argument("--camera-id", required=True, help="Nama sensor, mis. jetarm_cam atau laptop_webcam")
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("--label", default="", help="waste: item_id; color: color_red/green/blue")
    p.add_argument("--block-id", default="")
    p.add_argument("--card-id", default="", help="ID kartu fisik bila ada beberapa set")
    p.add_argument("--lighting", required=True, choices=LIGHTING)
    p.add_argument("--lux", default="", help="Hasil lux meter, bila ada")
    p.add_argument("--lighting-note", default="", help="Konfigurasi lampu bila tanpa lux meter")
    p.add_argument("--session", required=True, help="ID sesi; pose kamera tetap dalam satu sesi")
    p.add_argument("--pose-id", required=True)
    p.add_argument("--map-id", required=True)
    p.add_argument("--operator", required=True)
    p.add_argument("--dataset", default=os.path.join(ROOT, "dataset_jetarm"))
    p.add_argument("--config", default=os.path.join(ROOT, "config", "waste_items.json"))
    args = p.parse_args(argv)
    items = waste_items(args.config)
    meta = {
        "scene_type": args.kind, "label": args.label, "block_id": args.block_id,
        "card_id": args.card_id, "lighting": args.lighting, "lux": args.lux,
        "notes": args.lighting_note, "session_id": args.session, "camera_id": args.camera_id,
        "camera_pose_id": args.pose_id, "map_id": args.map_id, "operator": args.operator,
    }
    errs = check_meta(meta, items)
    if errs:
        p.error("; ".join(errs))
    cam = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        cap.release()
        p.exit(1, "Kamera tidak dapat dibuka. Periksa indeks kamera atau aplikasi lain yang menggunakannya.\n")
    saved = 0
    window = "Capture Dataset JetArm - S simpan, Q keluar"
    print("Dataset:", args.dataset, "| sesi:", args.session)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Frame kamera gagal dibaca.")
                break
            preview = frame.copy()  # overlay hanya di preview, tidak ikut tersimpan
            cv2.putText(preview, "%s %s %s | tersimpan: %d" % (args.kind, args.label, args.lighting, saved),
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")):
                try:
                    row = save_frame(frame, meta, args.dataset, items)
                    saved += 1
                    print("Tersimpan:", row["relative_path"], "| total sesi:", saved)
                except (ValueError, IOError) as e:
                    print("Gagal menyimpan:", e)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Jumlah foto baru:", saved)


if __name__ == "__main__":
    main()
