# Setup dan deployment di Jetson Nano (vision + GUI dry-run)

Status 2026-12-24: panduan ini disusun dari dependency aktual kode, **belum dijalankan di Jetson**.
Fakta Jetson di bawah adalah catatan lama (12 Des) dan harus diperiksa ulang di perangkat.
Yang bisa dideploy sekarang hanya vision + controller **dry-run dengan mock adapter**.
Tidak ada adapter ROS/SDK Hiwonder di repo; gerak fisik tetap BLOCKED (PRD §§6–9, Step 09/10).

## 1. Dependency aktual
| Kebutuhan | Dipakai oleh | Sumber di Jetson |
|---|---|---|
| Python ≥ 3.6 | semua | `python3` sistem (Ubuntu 18.04) |
| OpenCV (`cv2`) ≥ 3.2 (target, belum diuji runtime) | semua | paket sistem yang sudah ada |
| NumPy | semua | paket sistem yang sudah ada |
| tkinter | `sorting_gui.py` saja | paket `python3-tk` |
| Library standar | argparse, csv, json, glob, hashlib, zlib, uuid, dll. | ikut Python |

Tidak ada ROS, `cv_bridge`, rospkg, Pillow, YOLOv5/PyTorch, atau paket pip lain yang dibutuhkan.
`requirements.txt` hanya untuk laptop/PC; jangan `pip install` di Jetson (tanpa pin versi).

Pemeriksaan kompatibilitas yang sudah dilakukan (laptop, statis):
- Semua 30 file Python terlacak lolos `ast.parse(..., feature_version=(3, 6))`.
- Tidak ada API stdlib 3.7+ (dataclasses, `capture_output`, `fromisoformat`, `add_subparsers(required=)`, dll.).
- `findContours` memakai `[-2]` (aman OpenCV 3 dan 4+); OpenCL dimatikan hanya jika `cv2.ocl` ada.
- Belum diuji di runtime: OpenCV 3.2 untuk `findHomography(..., maxIters=)`, `ORB_create` param,
  `drawMarker`, decode `.webp`, dan `cv2.selectROI` (hanya alat `calibrate_color.py sample`;
  jalankan di laptop bila tidak tersedia).

## 2. Pemeriksaan read-only (owner, di Jetson, tanpa instalasi)
```bash
lsb_release -a; cat /etc/nv_tegra_release
python3 -c "import sys,cv2,numpy;print(sys.version);print(cv2.__version__,numpy.__version__)"
python3 -c "import cv2;print([l for l in cv2.getBuildInformation().splitlines() if 'WEBP' in l.upper() or 'GStreamer' in l])"
python3 -c "import tkinter;print(tkinter.TkVersion)"
echo $ROS_DISTRO $ROS_PYTHON_VERSION
ls /dev/video*
free -h; df -h ~
```
Catat hasil di `docs/environment.md` dan `PROGRESS.md`. Jika `tkinter` tidak ada, instalasi
`python3-tk` butuh persetujuan owner. **Jangan `sudo apt install python3-rospkg`** (di Melodic
menghapus paket ROS); bila kelak rospkg diperlukan: `pip3 install --user rospkg catkin_pkg`
setelah disetujui.

## 3. Menyalin kode dan aset
1. Owner: `git clone https://github.com/Alifsurya/jetarm.git` atau `git pull` di Jetson.
2. File yang tidak ikut Git, salin manual dari laptop bila diperlukan:
   - `vendor_reference/waste_cards_sheet.webp` (wajib untuk pengenalan Waste Card; sha256 dicek
     terhadap `config/waste_items.json`, salinan harus identik).
   - Dataset sintetis (`waste_dataset_synth_v1/`, 280 MB) hanya bila evaluasi ingin diulang di Jetson.
3. Jika OpenCV Jetson tidak dapat membaca `.webp` → program berhenti dengan
   `cannot decode sheet` (fail-closed). Solusi perlu keputusan owner (mis. salinan PNG + update hash
   config); jangan menonaktifkan cek hash diam-diam.

## 4. Smoke test di Jetson (tanpa robot bergerak)
```bash
cd jetarm
python3 -m unittest discover -s tests -v          # tidak butuh vendor sheet; Tk smoke perlu display
python3 main.py                                   # demo sintetis
python3 live_vision.py run --source 7 --no-display  # harus DISCONNECTED, 0 deteksi
python3 live_vision.py run --source 0 --no-display --max-frames 60 --log output/jetson_live.jsonl
python3 calibrate_workspace.py check --config config/calibration_hardware.template.json  # harus exit 1
python3 sort_dry_run.py --source 0 --max-frames 100 --free-zones all --log output/jetson_dry.jsonl
python3 sorting_gui.py --source 0                 # lewat NoMachine / layar lokal
```
Catat: versi, pass/fail, FPS (`fps_last`), latency Waste Card (`waste_recognition.py eval` bila
dataset disalin), pemakaian RAM. Hasil dry-run tetap **simulasi**, bukan bukti fisik.
Kamera CSI (bukan USB) butuh string pipeline GStreamer untuk `--source`; pipeline yang benar harus
diambil dari dokumentasi/hasil uji perangkat, belum diverifikasi di sini.

## 5. Yang tidak boleh dilakukan pada tahap ini
- Menjalankan contoh Orin, menebak ID servo, topic, alamat, pose atau batas gerak.
- Menganggap GUI Stop / NoMachine sebagai emergency stop.
- Memakai `config/calibration_sim.json` sebagai konfigurasi hardware (gerbang `mode=simulation` menolak).
Checklist lab lengkap: `docs/lab_checklist.md`.
