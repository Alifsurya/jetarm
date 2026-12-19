DATASET COLOR BLOCK - JETARM
18 gambar JPG (640 x 640 piksel) dan 18 label polygon YOLO, subset test publik.
Nama gambar disederhanakan; source_mapping.csv memuat nama asli.
Satu gambar test tidak disertakan karena watermark terlihat (block_06).
Sumber dataset: Red, Green, Blue Cube Detection, Roboflow user (workspace jakub-lof)
https://universe.roboflow.com/jakub-lof/red-green-blue-cube-detection/dataset/2
Salinan yang diunduh:
https://github.com/rulezcasa/color-sorting-bot/tree/main/Dataset/cube-images
Lisensi yang tercantum pada README.dataset.txt: CC BY 4.0
https://creativecommons.org/licenses/by/4.0/
Perubahan: nama file dan pemilihan subset, tidak mengubah piksel atau label.
Kelas label: 0=bluecube; 1=green cube; 2=red cube.
Label adalah polygon segmentasi dengan koordinat ternormalisasi, bukan bounding box.
Penggunaan: ekstrak folder dataset_color_block ke folder jetarm-object-sorting.
Dari terminal project, jalankan:
python3 main.py --image dataset_color_block/images/block_05.jpg
Hasil: output/hasil_deteksi.png.
Dataset bukan hasil akuisisi kamera JetArm. Gunakan sebagai uji awal.
Threshold LAB pada kode tahap 1 awalnya dibuat untuk warna sintetis; perlu kalibrasi.
