"""Tahap pertama: uji pengenalan balok warna dari gambar."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from vision.color_detector import annotate, detect_color_blocks, load_profile

ROOT = Path(__file__).resolve().parent


def load_colors(path=None):
    return load_profile(str(path or ROOT / "config" / "colors.json"))["colors"]


def demo_image():
    """Contoh buatan untuk uji logika; bukan dataset kamera."""
    frame = np.full((360, 640, 3), 210, dtype=np.uint8)
    cv2.rectangle(frame, (60, 115), (160, 215), (0, 0, 255), -1)
    cv2.rectangle(frame, (270, 115), (370, 215), (0, 255, 0), -1)
    cv2.rectangle(frame, (480, 115), (580, 215), (255, 0, 0), -1)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", help="Lokasi gambar balok asli; tanpa opsi gunakan demo.")
    parser.add_argument("--colors", default=str(ROOT / "config" / "colors.json"),
                        help="Profil LAB (default: profil demo sintetis, belum dikalibrasi)")
    parser.add_argument("--min-area", type=float, help="Timpa min_area dari profil")
    args = parser.parse_args()
    if args.min_area is not None and args.min_area <= 0:
        parser.error("--min-area harus positif")
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            parser.error("Gambar tidak dapat dibaca: " + args.image)
    else:
        frame = demo_image()

    profile = load_profile(args.colors)
    colors = profile["colors"]
    params = dict(profile["params"])
    if args.min_area is not None:
        params["min_area"] = args.min_area
    rejected = []
    detections = detect_color_blocks(frame, colors, rejected=rejected, **params)
    folder = ROOT / "output"
    folder.mkdir(exist_ok=True)
    target = folder / "hasil_deteksi.png"
    if not cv2.imwrite(str(target), annotate(frame, detections, colors)):
        raise RuntimeError("Tidak dapat menyimpan hasil deteksi.")
    if not args.image:
        cv2.imwrite(str(folder / "demo_input.png"), frame)

    print("Jumlah objek terdeteksi:", len(detections))
    print(json.dumps(detections, indent=2, ensure_ascii=False))
    print("Kandidat ditolak:", [(r["label"], r["reason"]) for r in rejected])
    print("Hasil gambar:", str(target))


if __name__ == "__main__":
    main()
