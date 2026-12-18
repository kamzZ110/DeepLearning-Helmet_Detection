# Deteksi Penggunaan Helm pada Pengendara Motor

Proyek penelitian **IS794 Deep Learning** (*Performance Comparison of YOLO26 and RT-DETR Models for Helmet Usage Detection on Motorcycle Riders*) yang membandingkan dua detektor *real-time* berbasis *end-to-end* tanpa *Non-Maximum Suppression* (**NMS-free**), yaitu **YOLO26m** (arsitektur konvolusional) dan **RT-DETR-L** (arsitektur *Transformer*), dengan **Faster R-CNN**, **YOLOv8m**, dan **YOLOv11m** sebagai *baseline*.

## Demo Streamlit

[Buka demo deteksi helm](https://deeplearning-helmetdetection-anzn2wfpp8bknso4kteakp.streamlit.app/)

- **Webcam live** — Klik **Start** dan izinkan kamera. *Preview* ditampilkan secara *real-time*, kotak deteksi dan label (`helmet` / `nohelmet`) beserta skor *confidence* diperbarui selama video berjalan.
- **Unggah foto** — Pilih gambar untuk melihat hasil deteksi dan ringkasan tingkat kepatuhan helm.
- *Catatan implementasi:* Pada artikel penelitian terbaru, **RT-DETR-L** direkomendasikan sebagai model terbaik dengan ambang *confidence* **0,75** (hasil *grid search* F1-score pada *validation set*). Sementara itu, file deployment di repo ini (`best.pt` dan `config.json`) saat ini menggunakan konfigurasi `YOLO26m` dengan penyesuaian ambang per kelas di `app.py` (`HELMET_CONFIDENCE = 0.75`, `NOHELMET_CONFIDENCE = 0.35`).

## Poster Penelitian

Poster kelompok merangkum tujuan penelitian, alur pengolahan dataset, dan ringkasan perbandingan hasil model.

<img width="890" height="1268" alt="image" src="https://github.com/user-attachments/assets/aaefdbd9-0496-4ef5-a615-5d42a1badcb3" />

## Metodologi & Dataset

Penelitian mengikuti kerangka kerja **CRISP-DM** (*Business Understanding*, *Data Understanding*, *Data Preparation*, *Modeling*, *Evaluation*, dan *Deployment*):

- **Dataset:** 400 foto pengendara motor yang dikumpulkan menggunakan *smartphone* (**200 `HELMET`**, **200 `NO-HELMET`**), dengan total **909 objek** beranotasi kotak pembatas (*bounding box*) kelas `helmet` dan `nohelmet`.
- **Karakteristik & Pra-pemrosesan:** Gambar terdiri dari format `.jpg` (296), `.heic` (69), `.jpeg` (34), dan `.png` (1) dengan dominasi orientasi potret (`78,5%`, median `9,14` megapiksel). Seluruh file `.heic` dikonversi ke RGB dengan orientasi EXIF yang diperbaiki, dilakukan pemeriksaan duplikat dengan *perceptual hash* (`pHash`, Hamming distance $d \le 8$), lalu dibagi dengan rasio **70/15/15** menjadi **280** gambar *training* (709 objek), **60** gambar *validation* (112 objek), dan **60** gambar *test* (88 objek).
- **Pelatihan:** Seluruh model diinisialisasi dari bobot *pretrained* COCO. Pada perbandingan lanjutan, **YOLO26m** dilatih `100` *epoch* pada resolusi `800 px` (AdamW, *cosine LR*), sedangkan **RT-DETR-L** dilatih `120` *epoch* pada resolusi `640 px` dengan augmentasi HSV, rotasi, *mosaic*, *mixup*, dan *copy-paste*.

## Hasil Evaluasi (Test Set)

| Model | Varian | Precision | Recall | F1-score | mAP50 | mAP50–95 | Params (M) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RT-DETR** | RT-DETR-L | **88,94%** | 83,9% | **86,36%** | **86,23%** | 40,9% | 31,99 |
| **YOLO26** | YOLO26m | 79,07% | 80,6% | 79,8% | 85,14% | 43,01% | 20,35 |
| **YOLOv11** *(baseline)* | YOLOv11m | 74,4% | **84,1%** | 78,9% | 84,84% | **45,55%** | 20,03 |
| **YOLOv8** *(baseline)* | YOLOv8m | 83,86% | 72,7% | 77,9% | 81,1% | 44,3% | 25,84 |
| **Faster R-CNN** *(baseline)* | ResNet-50 FPN | 80,4% | 78,4% | 79,4% | 83,2% | 41,2% | – |

### Ringkasan Temuan Utama

- **RT-DETR-L** meraih **Precision (88,94%)**, **F1-score (86,36%)**, dan **mAP50 (86,23%)** tertinggi—unggul `+5,08` poin persentase *precision* dibanding *baseline* terbaik (YOLOv8m) dan `+9,87` poin dibanding YOLO26m—serta menghasilkan *false positive* paling sedikit terhadap penutup kepala serupa helm (*beanie*, *hoodie*, topi).
- **YOLO26m** menghasilkan *bounding box* lebih rapat pada metrik ketat (**mAP50–95 43,01%** vs `40,9%`) dengan jumlah parameter **36% lebih sedikit** dan GFLOPs **35% lebih rendah** (pada `640 px`). Perpanjangan pelatihan dari `50` ke `100` *epoch* pada resolusi `800 px` meningkatkan *validation precision* YOLO26m sebesar `+4,1` poin dan mAP50 `+3,1` poin, sedangkan pelatihan lebih lama pada RT-DETR-L tidak menaikkan skor *validation*.
- Seluruh model masih menunjukkan *generalization gap* (*train–validation* mAP50) sebesar **0,064–0,271** akibat ukuran dataset yang kecil (280 gambar latih), sehingga perluasan dataset menjadi faktor utama untuk peningkatan performa ke depan.
- **RT-DETR-L** direkomendasikan untuk sistem pemantauan kepatuhan helm karena meminimalkan kesalahan penandaan pengendara yang sudah patuh (*false positive*), sedangkan **YOLO26m** menjadi alternatif ketika kapasitas perangkat keras terbatas.

## Struktur repo

```text
.
├── app.py
├── best.pt                 # Bobot model deployment
├── config.json             # Konfigurasi model dan threshold default
├── requirements.txt        # Dependensi Python
├── packages.txt            # Dependensi Linux untuk Streamlit Community Cloud
├── README.md
├── Poster_Kelompok5_Deteksi_Helm.pdf
└── assets/
    └── poster-is794.png
```

## Jalankan secara lokal

1. Pastikan `best.pt` dan `config.json` berada di samping `app.py`.
2. Buka terminal di folder repo dan jalankan perintah berikut:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Di Streamlit Community Cloud, gunakan `app.py` sebagai **Main file path**. Jika webcam berhenti di **Connecting**, cek izin kamera browser. Beberapa jaringan memerlukan relay TURN yang dapat dikonfigurasi melalui menu **Secrets** aplikasi.
