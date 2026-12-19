"""Ambil gambar dataset dari kamera lokal dengan OpenCV.

Tekan S untuk menyimpan frame asli dan Q/Esc untuk keluar.
Contoh: python3 capture_dataset.py --camera 0 --label merah
"""
import argparse
from datetime import datetime
from pathlib import Path
import re

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0,
                        help="Indeks kamera lokal, misalnya 0 atau 1")
    parser.add_argument("--label", required=True,
                        help="Nama kelas, misalnya merah, hijau, biru")
    parser.add_argument("--dataset", default="dataset_jetarm",
                        help="Folder dataset, relatif ke folder project")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("--camera harus >= 0")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("Nama kelas hanya boleh huruf, angka, _ dan -.")
    root = Path(__file__).resolve().parent
    folder = root / args.dataset / args.label
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        parser.exit(1, "Kamera tidak dapat dibuka. Periksa indeks kamera atau aplikasi lain yang menggunakannya.\n")

    folder.mkdir(parents=True, exist_ok=True)
    saved = 0
    window = "Capture Dataset JetArm - S simpan, Q keluar"
    print("Lokasi penyimpanan:", folder)
    print("Tekan S pada jendela kamera untuk menyimpan foto; Q atau Esc untuk keluar.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Frame kamera gagal dibaca.")
                break
            preview = frame.copy()
            cv2.putText(preview, "{} | tersimpan: {}".format(args.label, saved),
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = folder / ("{}_{}.jpg".format(args.label, stamp))
                if cv2.imwrite(str(filename), frame):
                    saved += 1
                    print("Tersimpan:", filename.name, "| total sesi:", saved)
                else:
                    print("Gagal menyimpan:", filename)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Jumlah foto baru:", saved)


if __name__ == "__main__":
    main()
