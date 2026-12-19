# JetArm Object Sorting — Tahap 1

Prototipe pengenalan Color Block merah, hijau, biru dengan OpenCV.
Tidak membutuhkan ROS, SDK JetArm, STM32, kamera, atau servo. Tidak mengirim perintah gerak.
Kode menggunakan sintaks Python 3.6+ dan bentuk API OpenCV 3/4+ untuk memudahkan porting.

## Menjalankan

Pilih interpreter Python yang dapat mengimpor cv2 dan numpy:
```bash
python3 -c "import sys, cv2, numpy; print(sys.version); print(cv2.__version__)"
```
Buka folder proyek, jalankan:
```bash
python3 main.py
python3 -m unittest discover -s tests
```
Demo membuat gambar sintetik berisi tiga kotak. Output gambar ada di output/hasil_deteksi.png.
Untuk menguji foto balok asli:
```bash
python3 main.py --image /lokasi/foto_balok.jpg
```
Di Windows gunakan interpreter Python yang sesuai, misalnya python bila perintah python3 tidak tersedia.

Nilai ambang LAB pada config/colors.json hanya nilai awal untuk demo warna murni.
Nilai tersebut harus dikalibrasi menggunakan kamera dan objek aktual. Filter area dan bentuk
segi empat bersifat heuristik, belum menjamin semua objek di luar kategori ditolak.
Pusat piksel (u,v) belum merupakan koordinat robot. Demo tidak mengukur keberhasilan sorting.

## Tahap lanjutan (belum diimplementasikan)

1. Akuisisi citra kamera dan kalibrasi threshold LAB.
2. Pengenalan Waste Card (citra referensi, evaluasi template/feature matching).
3. Kalibrasi kamera dan transformasi posisi ke sistem koordinat robot.
4. Controller simulasi dan validasi area kerja.
5. Adapter ROS1/SDK JetArm dan pengujian gerak aman.
6. Integrasi pick and place, pencatatan percobaan, dan evaluasi.
