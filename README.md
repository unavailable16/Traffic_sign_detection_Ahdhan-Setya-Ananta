# Deteksi Jenis Rambu Lalu Lintas Menggunakan YOLO11

```{=html}
```
[![Tonton Video Penjelasan
Proyek](https://youtu.be/8G1VcfBD-bs?si=wXMmPDD4JoPP46lH)]

**Video penjelasan proyek:** [Tonton di
YouTube](https://youtu.be/8G1VcfBD-bs?si=wXMmPDD4JoPP46lH)

------------------------------------------------------------------------

## 1. Deskripsi Proyek

Proyek ini menerapkan **YOLO11n (You Only Look Once Nano)** untuk
mendeteksi lokasi dan mengenali jenis rambu lalu lintas pada citra
digital. Hasil prediksi berupa bounding box, label kelas, dan confidence
score.

Model awal `yolo11n.pt` merupakan model pretrained Ultralytics yang
dilatih pada dataset COCO. Model tersebut kemudian di-*fine-tune*
menggunakan dataset rambu lalu lintas dari Roboflow agar dapat mengenali
sepuluh kelas pada proyek ini.

## 2. Tautan Dataset dan Model

### Dataset

-   **Nama:** Traffic Sign Detection
-   **Sumber:** Roboflow Universe
-   **Versi:** 8
-   **Format:** YOLOv8
-   **Tautan:** [Traffic Sign Detection -- Roboflow
    Universe](https://universe.roboflow.com/university-km5u7/traffic-sign-detection-yolov8-awuus/dataset/8)

Dataset diunduh melalui Roboflow menggunakan API key. Ikuti ketentuan
lisensi dan atribusi pada halaman dataset. File `data.yaml` mencantumkan
lisensi CC BY 4.0.

### Model

-   **Model:** YOLO11n
-   **Dokumentasi:** [Ultralytics
    YOLO11](https://docs.ultralytics.com/models/yolo11/)
-   **Repositori:**
    [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
-   **Bobot awal:** `yolo11n.pt`, dapat diunduh otomatis oleh
    Ultralytics saat model dipanggil pertama kali.
-   **Bobot hasil fine-tuning:** `best.pt`, dihasilkan setelah training.
    Lokasi umumnya berada di
    `runs/traffic_sign/yolo11n_traffic_sign_gpu_v2/weights/best.pt` atau
    folder run yang ditentukan pada kode.

> **Catatan:** `best.pt` adalah bobot hasil training proyek ini, bukan
> bobot awal resmi YOLO11. Jika ingin membagikan model hasil training,
> unggah `best.pt` ke GitHub Releases atau penyimpanan lain, lalu ganti
> tautan berikut dengan tautan unduhan yang benar: **\[Unduh model hasil
> training -- tambahkan tautan di sini\]**. Jangan menggunakan tautan
> yang belum tersedia.

## 3. Dataset

Dataset berisi **2.642 gambar** dengan pembagian berikut:

  Subset         Jumlah gambar Kegunaan
  ------------ --------------- --------------------------------------
  Training               2.347 Melatih dan menyesuaikan bobot model
  Validation               219 Memantau performa selama training
  Testing                   76 Evaluasi setelah training
  **Total**          **2.642** 

Pada proses training, terdapat tiga data yang diabaikan karena masalah
format/ketidaksesuaian anotasi. Karena itu, jumlah data efektif yang
diproses dapat sedikit berbeda dari jumlah file pada pembagian dataset.

### Kelas rambu

Dataset memiliki sepuluh kelas: 1. `hump` 2. `no entry` 3.
`no overtaking` 4. `no stopping` 5. `no u turn` 6. `parking` 7.
`roadwork` 8. `roundabout` 9. `speed limit 40` 10. `stop`

Nama kelas mengikuti label asli dataset.

### Informasi visual dan anotasi yang diproses

Dataset merupakan dataset **object detection**. Setiap gambar memiliki
anotasi bounding box yang menunjukkan posisi objek rambu beserta ID
kelasnya. Model mempelajari informasi gambar dan anotasi tersebut untuk
mengenali lokasi serta kategori objek.

Karakteristik visual yang dapat dipelajari CNN pada YOLO meliputi: -
**Warna:** variasi warna rambu, misalnya merah, biru, putih, atau
kuning. - **Bentuk dan kontur:** bentuk geometris, seperti lingkaran
atau segitiga. - **Tepi (edges):** batas objek, garis, dan bentuk
simbol. - **Tekstur dan pola:** pola visual pada permukaan dan simbol
rambu.

Fitur-fitur tersebut **dipelajari otomatis oleh jaringan CNN selama
training**, bukan diekstraksi satu per satu secara manual seperti
histogram warna, GLCM, atau Canny.

### Pemrosesan data oleh pipeline YOLO

Secara umum, pipeline Ultralytics menangani: - Pembacaan gambar dan
anotasi dalam format YOLO. - Penyesuaian ukuran gambar ke `imgsz=640`
dengan mempertahankan rasio/aspek gambar. - Normalisasi nilai piksel
sesuai pipeline model. - Augmentasi selama training, seperti variasi
warna HSV dan Mosaic, sesuai konfigurasi pipeline. - Penggunaan bounding
box dan label kelas sebagai target pembelajaran.

Proyek ini **tidak** menerapkan secara manual morphological opening,
thresholding, grayscale, Gaussian blur, Canny, atau GLCM sebagai tahapan
terpisah.

## 4. Kebutuhan Sistem

### Perangkat lunak

-   Windows 10/11 (petunjuk instalasi menggunakan PowerShell).
-   Python **3.11.9**.
-   Visual Studio Code.
-   Ekstensi VS Code: **Python** dan **Jupyter** dari Microsoft.
-   Git (opsional, untuk clone repositori).

### Perangkat keras

Training dapat dijalankan menggunakan CPU atau GPU yang didukung
PyTorch. GPU NVIDIA dengan dukungan CUDA disarankan agar training lebih
cepat.

Perangkat yang digunakan saat pengembangan: - CPU: AMD Ryzen 5 7535HS. -
RAM: 16 GB. - GPU: NVIDIA GeForce RTX 4050 Laptop GPU. - VRAM: 6 GB.

Spesifikasi tersebut merupakan perangkat pengembangan, bukan persyaratan
minimum mutlak.

## 5. Persiapan dan Instalasi

### Langkah 1 --- Instal Python 3.11.9

Unduh dari halaman resmi [Python
3.11.9](https://www.python.org/downloads/release/python-3119/).

Saat instalasi Windows: 1. Jalankan installer. 2. Centang **Add Python
to PATH** jika tersedia. 3. Lanjutkan instalasi. 4. Buka terminal baru
dan periksa versi:

``` powershell
python --version
```

Pastikan versinya `Python 3.11.9`. Jika perintah `python` mengarah ke
versi lain, gunakan:

``` powershell
py -3.11 --version
```

### Langkah 2 --- Instal Visual Studio Code

Unduh [Visual Studio Code](https://code.visualstudio.com/), kemudian
pasang ekstensi **Python** dan **Jupyter** melalui menu Extensions.

### Langkah 3 --- Unduh repositori

Jika repositori sudah diunggah ke GitHub:

``` powershell
git clone https://github.com/USERNAME/REPOSITORY.git
cd REPOSITORY
```

Ganti `USERNAME` dan `REPOSITORY` sesuai alamat repositori Anda.
Alternatifnya, gunakan **Code → Download ZIP**, lalu ekstrak.

### Langkah 4 --- Buat dan aktifkan virtual environment

Jalankan dari terminal pada folder proyek:

``` powershell
py -3.11 -m venv venv
```

Aktifkan pada PowerShell:

``` powershell
.\venv\Scripts\Activate.ps1
```

Jika PowerShell menolak eksekusi skrip, jalankan pada terminal yang
sama:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Lalu aktifkan kembali:

``` powershell
.\venv\Scripts\Activate.ps1
```

Jika menggunakan Command Prompt (CMD):

``` bat
venv\Scripts\activate.bat
```

### Langkah 5 --- Instal library

Pastikan `venv` aktif, lalu perbarui pip:

``` powershell
python -m pip install --upgrade pip
```

Jika repositori memiliki `requirements.txt`:

``` powershell
python -m pip install -r requirements.txt
```

Jika file tersebut tidak tersedia, library utama yang diperlukan antara
lain:

``` powershell
python -m pip install ultralytics roboflow matplotlib pillow jupyter ipykernel
```

**PyTorch dan CUDA:** instalasi PyTorch yang mendukung GPU harus
disesuaikan dengan driver NVIDIA dan pilihan CUDA yang tersedia pada
halaman resmi [PyTorch Get
Started](https://pytorch.org/get-started/locally/). Ikuti perintah
instalasi yang direkomendasikan di sana. Menginstal CUDA Toolkit saja
tidak otomatis membuat PyTorch dapat menggunakan GPU. Periksa
`torch.cuda.is_available()` setelah instalasi. Jika hasilnya `False`,
program masih dapat dicoba menggunakan CPU, tetapi training mungkin
lebih lambat.

### Langkah 6 --- Daftarkan kernel Jupyter

Dengan `venv` masih aktif:

``` powershell
python -m ipykernel install --user --name traffic-sign-yolo --display-name "Python 3.11.9 (Traffic Sign YOLO)"
```

## 6. Menyiapkan Dataset dan API Key Roboflow

Dataset diunduh dari Roboflow melalui notebook atau skrip proyek,
sehingga diperlukan akun dan API key Roboflow.

1.  Buka [Roboflow](https://roboflow.com/) dan masuk ke akun.
2.  Buka [halaman dataset Traffic Sign Detection versi
    8](https://universe.roboflow.com/university-km5u7/traffic-sign-detection-yolov8-awuus/dataset/8).
3.  Ikuti petunjuk Roboflow untuk mendapatkan API key.
4.  Masukkan API key melalui mekanisme yang digunakan notebook, misalnya
    `getpass`, atau environment variable jika kode sudah mendukungnya.
5.  Jalankan sel pengunduhan dataset pada notebook.

**Keamanan:** jangan menuliskan API key langsung pada kode yang
dipublikasikan. Jangan mengunggah API key, file `.env`, atau kredensial
pribadi ke GitHub. Jika API key terlanjur terunggah, cabut atau ganti
melalui akun Roboflow.

Setelah unduh berhasil, pastikan folder dataset dan file `data.yaml`
tersedia. Lokasi folder mengikuti konfigurasi kode.

## 7. Menjalankan Program

1.  Buka folder proyek di Visual Studio Code.
2.  Aktifkan virtual environment.
3.  Buka file notebook `.ipynb`.
4.  Klik pemilih kernel di kanan atas notebook.
5.  Pilih kernel **Python 3.11.9 (Traffic Sign YOLO)** atau interpreter
    yang menunjuk ke `venv`.
6.  Jalankan sel notebook secara berurutan dari atas ke bawah.

### Urutan proses dalam notebook

1.  **Import library** --- memanggil library yang diperlukan.
2.  **Pemeriksaan lingkungan** --- memeriksa versi Python/PyTorch dan
    ketersediaan GPU/CUDA.
3.  **Pengunduhan dataset** --- mengambil dataset dari Roboflow.
4.  **Pemeriksaan dataset** --- memeriksa struktur folder, anotasi,
    jumlah gambar, dan kelas pada `data.yaml`.
5.  **Visualisasi sampel** --- menampilkan gambar dan anotasinya.
6.  **Memuat model awal** --- memuat `yolo11n.pt`.
7.  **Training/fine-tuning** --- menyesuaikan model menggunakan dataset
    rambu.
8.  **Evaluasi** --- mengukur performa pada data testing.
9.  **Prediksi** --- menguji gambar baru dan menampilkan hasil deteksi.

Konfigurasi training proyek: - Epoch maksimum: `50` - Image size:
`640` - Batch size: `4` - Patience: `15` - Workers: `0` - Device: GPU
(`0`) jika CUDA tersedia.

Setelah training, bobot terbaik disimpan sebagai `best.pt` pada
direktori hasil training.

> **Penting:** jalankan notebook (`.ipynb`) melalui Jupyter di VS Code,
> bukan sebagai file Python biasa melalui Code Runner. Notebook harus
> dijalankan menggunakan kernel Jupyter.

## 8. Menguji Prediksi pada Gambar

Setelah training, siapkan gambar rambu dan sesuaikan variabel
`IMAGE_PATH` pada sel prediksi dengan lokasi gambar tersebut.

Contoh:

``` python
IMAGE_PATH = "rambu4.jpg"

predictions = best_model.predict(
    source=IMAGE_PATH,
    conf=0.25,
    imgsz=640,
    save=True
)
```

Pastikan `best_model` sudah berisi model yang dimuat dari bobot
`best.pt`. Sesuaikan nama variabel atau lokasi file jika berbeda pada
notebook.

Hasil prediksi menampilkan lokasi objek, label kelas, dan confidence
score. Confidence score bukan jaminan prediksi pasti benar; hasil tetap
perlu dibandingkan dengan gambar asli.

## 9. Hasil Evaluasi Proyek

Berdasarkan evaluasi pada 76 gambar testing dengan total 79 objek,
hasilnya:

  Metrik                Hasil
  ----------- ---------------
  Precision     0.959 (95,9%)
  Recall        0.882 (88,2%)
  mAP50         0.937 (93,7%)
  mAP50-95      0.825 (82,5%)

Pada pengujian gambar `rambu4.jpg`, model memprediksi kelas `roundabout`
dengan confidence score **80,77%**.

Hasil ini merupakan hasil eksperimen pada dataset dan konfigurasi
proyek. Performa pada gambar dengan kondisi jalan, kamera, pencahayaan,
atau wilayah berbeda dapat berubah.

## 10. Struktur Folder

Struktur aktual dapat berbeda sesuai isi repositori dan lokasi dataset.
Contoh susunan:

``` text
Traffic_Sign_YOLO_Project/
│
├── Traffic_Sign_Detection.ipynb
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml
│
├── runs/
│   └── traffic_sign/
│       └── yolo11n_traffic_sign_gpu_v2/
│           └── weights/
│               ├── best.pt
│               └── last.pt
│
└── rambu4.jpg
```

Nama folder dataset dan direktori hasil training mengikuti konfigurasi
kode. Susunan di atas merupakan ilustrasi, bukan keharusan bahwa semua
folder sudah tersedia sejak awal.

## 11. Kendala Umum

### `ModuleNotFoundError`

Contoh: `No module named 'roboflow'` atau
`No module named 'ultralytics'`.

Penyebab umum: library belum terinstal pada environment yang sedang
digunakan. Aktifkan `venv`, instal dependensi, lalu pastikan kernel
notebook menggunakan interpreter dari `venv` yang sama.

### Notebook menggunakan interpreter yang salah

Pilih kernel Jupyter yang sesuai dengan virtual environment melalui
pemilih kernel di VS Code.

### `torch.cuda.is_available()` menghasilkan `False`

Periksa driver NVIDIA dan instalasi PyTorch. Gunakan petunjuk resmi
[PyTorch Get Started](https://pytorch.org/get-started/locally/). Jika
GPU belum dapat digunakan, training dapat dijalankan menggunakan CPU
sesuai konfigurasi kode.

### Dataset atau `data.yaml` tidak ditemukan

Pastikan unduhan Roboflow berhasil, direktori kerja notebook benar, dan
lokasi `data.yaml` sesuai dengan path pada kode.

### File `best.pt` tidak ditemukan

Pastikan training selesai dan periksa folder `weights` pada direktori
hasil training. Nama folder run dapat berbeda jika konfigurasi `project`
atau `name` diubah.

## 12. Catatan Sebelum Mengunggah ke GitHub

-   Sertakan notebook, `requirements.txt`, README, dan skrip pendukung
    yang memang digunakan.
-   Jangan mengunggah API key, token, password, atau file `.env`.
-   Jangan mengunggah virtual environment `venv/`.
-   Pertimbangkan untuk tidak mengunggah seluruh dataset dan hasil
    training jika ukurannya besar. Sertakan tautan sumber dataset dan
    petunjuk pengunduhan.
-   Jika `best.pt` terlalu besar untuk Git biasa, gunakan GitHub
    Releases atau penyimpanan file yang sesuai.
-   Patuhi lisensi dan ketentuan atribusi dataset.
-   Ganti `USERNAME`, `REPOSITORY`, `VIDEO_ID`, dan tautan unduhan model
    dengan informasi repositori Anda sebelum dipublikasikan.

------------------------------------------------------------------------

## Referensi

1.  [Roboflow Universe -- Traffic Sign Detection, Version
    8](https://universe.roboflow.com/university-km5u7/traffic-sign-detection-yolov8-awuus/dataset/8)
2.  [Ultralytics -- YOLO11
    Documentation](https://docs.ultralytics.com/models/yolo11/)
3.  [Ultralytics GitHub
    Repository](https://github.com/ultralytics/ultralytics)
4.  [Python 3.11.9
    Downloads](https://www.python.org/downloads/release/python-3119/)
5.  [PyTorch -- Get Started](https://pytorch.org/get-started/locally/)
6.  [Visual Studio Code](https://code.visualstudio.com/)
