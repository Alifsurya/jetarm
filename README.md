# JetArm Object Sorting

Lengan robot Hiwonder JetArm (target Jetson Nano) menyortir 3 Color Block dan 12 Waste Card
(4 kelompok sampah) ke 7 zona pada map resmi, dengan OpenCV klasik:
Color Block = LAB + kontur; Waste Card = ORB + homografi + NCC (tanpa YOLO/neural network).

**Status:** vision, kalibrasi (matematika), controller sorting dan GUI sudah diuji di laptop pada
data sintetis/mock (dry-run). Belum ada adapter robot, kalibrasi fisik, atau data kamera JetArm
untuk Waste Card. Program **tidak mengirim perintah gerak**; hasil simulasi bukan hasil fisik.
Simulator 3D (hanya laptop) menyortir 64/64 objek; Jetson Nano dan robot fisik: **PENDING_HARDWARE**.

## Menjalankan (laptop)
```bash
python -m pip install -r requirements.txt     # tanpa pin versi; Jetson: lihat docs/jetson_setup.md
python -m unittest discover -s tests
python main.py                                  # demo deteksi warna sintetis -> output/
python live_vision.py run --source 0            # live camera/folder/video, ROI, stabilitas
python sort_dry_run.py --source <video|folder|0> --free-zones all   # controller + mock adapter
python sorting_gui.py --source 0                # GUI operator (DRY-RUN)
python simulate_3d.py --app                     # simulator 3D (env jetarm-sim), atau klik dua kali Start_JetArm.bat
```
Di Jetson gunakan `python3`. Pengenalan Waste Card butuh `vendor_reference/waste_cards_sheet.webp`
(tidak ikut Git; lihat `docs/waste_dataset.md`).

## Modul dan dokumentasi
| Fitur | Kode | Dokumen |
|---|---|---|
| Deteksi Color Block LAB | `vision/color_detector.py`, `calibrate_color.py` | `docs/color_calibration.md` |
| Dataset sintetis / asli | `waste_dataset.py`, `capture_dataset.py`, `real_dataset.py` | `docs/waste_dataset.md`, `docs/real_dataset.md` |
| Pengenalan 12 Waste Card | `vision/waste_matcher.py`, `waste_recognition.py` | `docs/waste_recognition.md` |
| Live camera, ROI, objek campuran | `vision/live.py`, `vision/workspace.py`, `live_vision.py` | `docs/live_vision.md` |
| Kamera → koordinat robot | `vision/calibration.py`, `calibrate_workspace.py` | `docs/calibration.md` |
| Controller sorting + mock, GUI | `sorting/controller.py`, `robot/mock_adapter.py`, `sort_dry_run.py`, `sorting_gui.py` | `docs/sorting.md` |
| Simulator 3D (laptop) | `simulate_3d.py`, `simulation/` | `docs/simulation.md`, hasil uji: `docs/step07_release/README.md` |
| Deploy Jetson Nano | — | `docs/jetson_setup.md` |
| Sisa pekerjaan lab | — | `docs/lab_checklist.md` |

## Batasan penting
- `config/colors.json` adalah ambang demo; `config/colors_public_v1.json` hanya eksplorasi data publik.
  Belum ada profil LAB terkalibrasi kamera JetArm.
- Akurasi Waste Card (3.600 citra sintetis, artwork sama dengan template) adalah uji pipeline, bukan
  akurasi kamera JetArm.
- `config/colors_sim3d.json` (termasuk batas luas 4000 px²) hanya untuk simulator. Profil kamera fisik tetap terpisah
  dan batas itu tidak boleh disalin tanpa kalibrasi.
- `config/calibration_sim.json` sintetis dan tidak pernah lolos gerbang live;
  `config/calibration_hardware.template.json` masih kosong.
- GUI Stop adalah stop perangkat lunak, **bukan** emergency stop. Mode hardware dinonaktifkan sampai
  SDK resmi, kalibrasi, dan prosedur keselamatan terverifikasi.
