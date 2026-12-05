# EDA-data-EMR

Repositori ini berisi rangkaian pengerjaan Eksplorasi Data (EDA), Clustering, Data Balancing (SMOTE), dan Klasifikasi pada dataset Rekam Medis Elektronik (EMR).

## Struktur Repositori

### Notebook
- `modul_EDA.ipynb` — Exploratory Data Analysis (EDA) awal pada dataset EMR.
- `modul_clustering_EDA.ipynb` — Clustering data EMR menggunakan K-Means menjadi 3 cluster layanan.
- `smote.ipynb` — Eksperimen *pure* SMOTE dan pencangkokan data sintetik ke dataset asli untuk menyeimbangkan kelas.
- `klasifikasi_emr.ipynb` — Pemodelan klasifikasi menggunakan Random Forest dan optimasi hyperparameter dengan GridSearchCV.
- `Klasifikasi_Data_EMR_dengan_GridSearcvCV_dan_Random_Forest.ipynb` — Notebook klasifikasi Random Forest dengan GridSearchCV.

### Dataset dan Output
- `dataset.xlsx` / `aha_dataset.csv` — Dataset awal.
- `Hasil_Clustering_EMR.xlsx` — Dataset hasil clustering K-Means (9.988 baris, 3 cluster).
- `Hasil_Pure_SMOTE_EMR.xlsx` / `Hasil_Pure_SMOTE_EMR.csv` — Output *pure* SMOTE beserta bukti transformasi One-Hot Encoding.
- `Hasil_SMOTE_EMR.xlsx` / `Hasil_SMOTE_EMR.csv` / `Hasil_SMOTE_EMR_updated.xlsx` — Dataset akhir hasil pencangkokan data sintetik ke dataset asli (14.895 baris, distribusi seimbang 4.965 baris per cluster).

### Laporan dan Visualisasi
- `Laporan_Praktikum_SMOTE_Klasifikasi.md` — Laporan lengkap praktikum SMOTE dan klasifikasi Random Forest.
- `figures/` — Kumpulan grafik hasil visualisasi distribusi data, perbandingan SMOTE, *confusion matrix*, *feature importance*, dan hasil prediksi.

## Ringkasan Alur Kerja

1. **Clustering (K-Means)**
   Dataset awal berjumlah 9.988 baris terbagi menjadi 3 cluster:
   - Cluster 0: Layanan Dasar & Gigi Pemerintah (3.344 baris)
   - Cluster 1: Layanan Kesehatan Swasta Campuran (4.965 baris)
   - Cluster 2: Layanan Spesialis Pemerintah (1.679 baris)

2. **Data Balancing (SMOTE)**
   - Fitur kategorikal (`diagnosa`, `rumah`, `area`, `tipe`, `institusi`, `biaya berobat`) di-encode menggunakan One-Hot Encoding.
   - Sebanyak 4.907 baris sintetik dari hasil SMOTE dicangkokkan ke 9.988 baris data asli sehingga menghasilkan 14.895 baris data dengan distribusi seimbang (4.965 baris per cluster).

3. **Klasifikasi (Random Forest + GridSearchCV)**
   - Pembagian data 80:20 (11.916 data latih, 2.979 data uji) dengan `stratify=y`.
   - Optimasi hyperparameter menggunakan `GridSearchCV` (5-fold cross-validation, 162 kombinasi parameter).
   - Parameter terbaik: `n_estimators=50`, `max_depth=15`, `min_samples_split=2`, `min_samples_leaf=1` dengan akurasi validasi silang 100,00%.

## Kebutuhan Lingkungan

Untuk menjalankan notebook, pastikan pustaka Python berikut sudah terpasang:
- `pandas`
- `numpy`
- `scikit-learn`
- `imbalanced-learn`
- `matplotlib`
- `seaborn`
- `openpyxl`
