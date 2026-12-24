# Checklist pekerjaan laboratorium yang belum selesai

Per 2026-12-24 semua langkah di bawah **belum dikerjakan**. Kode/tooling-nya sudah LOCAL_PASS di
laptop (sintetis/mock). Hasil simulasi tidak dihitung sebagai hasil penelitian atau bukti fisik.
Centang hanya dengan bukti (file, perintah, tanggal) yang dicatat di `PROGRESS.md`.

## A. Jetson Nano (Step 00, 11) — read-only dulu
- [ ] Pemeriksaan runtime di `docs/jetson_setup.md` §2 (OS, Python, cv2, numpy, tkinter, webp, kamera).
- [ ] `python3 -m unittest discover -s tests` di Jetson; catat pass/fail.
- [ ] FPS `live_vision.py` mode auto vs `--color-only`; latency Waste Card; RAM.
- [ ] `sorting_gui.py --source <kamera>` lewat NoMachine dengan pengawasan lokal.
- [ ] Keputusan owner: instal `python3-tk` bila tidak ada (butuh persetujuan).

## B. Map dan data asli (Step 01B)
- [ ] Foto setup + map kosong dari pose observasi; konfirmasi petak merah/hijau (tulisan R/G).
- [ ] Inventaris kartu fisik vs sheet resmi (teks, ukuran); ukuran blok (30/40 mm) dan kartu (mm).
- [ ] Catat pose kamera/observasi.
- [ ] Capture Waste Card asli (target 600) sesi normal + redup, per item, dengan `capture_dataset.py`.
- [ ] Capture mixed (target 200), negatif/kosong/unknown (target 100).
- [ ] Audit 54 foto warna lama (approve/reject, pencahayaan); tambah foto warna di map (target 300).
- [ ] Anotasi + `real_dataset.py build`; split per sesi, test dibekukan.

## C. Kalibrasi warna LAB (Step 02)
- [ ] Sesi warna + kosong di map resmi (normal/redup); `calibrate_color.py sample/fit` pada sesi fit.
- [ ] Evaluasi holdout sesi lain; uji penolakan petak tercetak di map.

## D. Live camera dan ROI (Step 03)
- [ ] Gambar ROI + zona eksklusi (`live_vision.py roi`) dari frame map kosong; status masih DRAWN_UNVERIFIED sampai diverifikasi.
- [ ] Tanda tangan preview live di kamera JetArm; uji stale/putus kabel kamera.

## E. Waste Card kamera asli (Step 05B)
- [ ] Tuning ulang ambang (min_inliers/min_ncc/min_margin) pada validasi asli; bekukan; uji holdout asli.
- [ ] Kasus unknown/ambiguous/parsial dari kartu fisik.

## F. Objek campuran (Step 06)
- [ ] Scene campuran + negatif asli: cek warna pada cetakan kartu, satu target stabil.

## G. Kalibrasi kamera→robot (Step 07)
- [ ] Jawab: satu kalibrasi per tinggi blok atau ukuran blok tetap? nilai `tolerance_mm`? cara ukur xy titik kalibrasi di frame robot?
- [ ] Intrinsik dari chessboard (`calibrate_workspace.py intrinsics`).
- [ ] ≥4 titik kalibrasi + titik validasi terukur; residual ≤ toleransi.
- [ ] Ukur dan verifikasi pose 7 zona tujuan; area kerja + keep-out.
- [ ] `calibrate_workspace.py check` lulus pada config hardware (bukan sim).

## H. Adapter dan gerak (Step 09, 10) — BLOCKED, ditunda owner
- [ ] Dapatkan dan verifikasi SDK/driver resmi Hiwonder untuk Jetson Nano (bukan contoh Orin); keputusan owner soal `jetarm_diy` vs antarmuka resmi.
- [ ] ID servo, topic/service, batas sendi, pose home dari sumber resmi (file + halaman).
- [ ] Mekanisme stop fisik yang efektif + prosedur; orang di luar jangkauan.
- [ ] Uji pick & place terawasi, operator mengotorisasi.

## I. Evaluasi fisik (Step 12) — BLOCKED
- [ ] 140 percobaan end-to-end sesuai PRD; counter `verified` (bukan `simulated`).
