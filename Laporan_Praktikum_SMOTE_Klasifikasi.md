# Laporan Praktikum Machine Learning: Data Balancing (SMOTE) & Klasifikasi Data EMR (Random Forest + GridSearchCV)

Laporan ini disusun sebagai dokumentasi lengkap pengerjaan **Panduan Praktikum SMOTE — Data Modelling (Klasifikasi)** menggunakan dataset hasil clustering rekam medis elektronik (`Hasil_Clustering_EMR.xlsx`).

Seluruh implementasi dibagi ke dalam dua notebook terpisah sesuai instruksi modul:
1. **Notebook Data Balancing (SMOTE):** [`smote.ipynb`](smote.ipynb) → menyimpan hasil *pure* SMOTE ke [`Hasil_Pure_SMOTE_EMR.xlsx`](Hasil_Pure_SMOTE_EMR.xlsx) / [`Hasil_Pure_SMOTE_EMR.csv`](Hasil_Pure_SMOTE_EMR.csv), lalu mengambil data sintetiknya untuk dicangkok ke dataset awal menjadi [`Hasil_SMOTE_EMR.xlsx`](Hasil_SMOTE_EMR.xlsx) / [`Hasil_SMOTE_EMR.csv`](Hasil_SMOTE_EMR.csv)
2. **Notebook Model Klasifikasi:** [`klasifikasi_emr.ipynb`](klasifikasi_emr.ipynb)

---

## a. Penjelasan SMOTE yang Dilakukan, Temuan, Action, dan Visualisasi Hasil

### 1. Pengecekan Keseimbangan Kelas (*Checking Class Balance*)
Dataset awal (`Hasil_Clustering_EMR.xlsx`, sheet `Hasil_Clustering_Interpretasi`) terdiri dari **9.988 baris** dan terbagi ke dalam 3 cluster hasil K-Means Clustering:

| Cluster | Interpretasi Layanan | Jumlah Data Awal | Persentase |
| :---: | :--- | :---: | :---: |
| `0` | **Layanan Dasar & Gigi Pemerintah** *(100% Pemerintah; Dokter Umum 51,29% & Dokter Gigi 48,71%)* | 3.344 | 33,48% |
| `1` | **Layanan Kesehatan Swasta Campuran** *(100% Swasta; Spesialis, Umum & Gigi merata)* | 4.965 | 49,71% |
| `2` | **Layanan Spesialis Pemerintah** *(100% Pemerintah; 99,94% Dokter Spesialis)* | 1.679 | 16,81% |
| **Total** | | **9.988** | **100,00%** |

Rasio ketidakseimbangan (*imbalance ratio*) antara kelas mayoritas (`4.965`) dan minoritas (`1.679`) mencapai **2,96x**, sehingga dataset **tidak seimbang (*imbalanced*)** dan perlu dilakukan *oversampling* menggunakan teknik **SMOTE** (*Synthetic Minority Over-sampling Technique*).

![Distribusi Sebelum SMOTE](figures/01_distribusi_sebelum_smote.png)

### 2. Temuan pada Eksperimen *Pure* SMOTE
Sebelum menjalankan SMOTE, 6 fitur kategorikal EMR (`diagnosa`, `rumah`, `area`, `tipe`, `institusi`, `biaya berobat`) ditransformasikan menggunakan **One-Hot Encoding** (`pd.get_dummies`) menjadi 46 kolom biner. Ketika diuji langsung menggunakan `SMOTE(random_state=42)` (*pure* SMOTE), ditemukan dua permasalahan utama:

1. **Temuan 1 — *Pure* SMOTE dengan `dtype=int` menghasilkan vektor *all-zero* (kategori hilang):**
   Karena `SMOTE` melakukan interpolasi linear antar tetangga terdekat ($x_{\text{new}} = x_i + \lambda(x_{\text{nn}} - x_i)$), saat kolom OHE bertipe `int`, nilai pecahan hasil interpolasi terpotong menjadi `0`. Dari **4.907 baris sintetik** yang terbentuk, ribuan baris kehilangan kategorinya (`sum != 1`):
   - `diagnosa`: **1.958 baris** tanpa kategori
   - `rumah`: **1.530 baris** tanpa kategori
   - `area`: **658 baris** tanpa kategori
   - `biaya berobat`: **612 baris** tanpa kategori
   - `tipe`: **50 baris** tanpa kategori
2. **Temuan 2 — *Pure* SMOTE dengan `dtype=float` menghasilkan nilai pecahan:**
   Pada tipe `float`, jumlah bobot per grup fitur tetap `= 1,0`, namun terdapat **9.616 sel bernilai pecahan** (bukan `0` atau `1`, misalnya `0,63` dan `0,37`), yang tidak merepresentasikan satu kategori diskrit yang valid.

### 3. Action yang Dilakukan (Cangkok Hasil SMOTE ke Dataset Asli)
Sesuai arahan modul (*"cangkok hasil SMOTE sesuai kebutuhan ke dataset asli, jangan menggunakan pure hasil SMOTE asli"*), dilakukan langkah perbaikan berikut:
1. Menjalankan `SMOTE(random_state=42)` pada data OHE bertipe `float`, melakukan *inverse-transform* (`idxmax` per grup fitur) agar kembali menjadi label kategori yang terbaca (`diagnosa`, `rumah`, `area`, `tipe`, `institusi`, `biaya berobat`), lalu menyimpan seluruh hasil *pure* SMOTE ke [`Hasil_Pure_SMOTE_EMR.xlsx`](Hasil_Pure_SMOTE_EMR.xlsx) (sheet utama `Hasil_Pure_SMOTE`, dilengkapi sheet bukti OHE mentah `Pure_SMOTE_OHE_Float` & `Pure_SMOTE_OHE_Int`) serta [`Hasil_Pure_SMOTE_EMR.csv`](Hasil_Pure_SMOTE_EMR.csv).
2. Membaca kembali hasil *pure* SMOTE tersebut dan mengambil **hanya 4.907 baris sintetik** yang dibutuhkan (`Sumber_Baris == 'Sintetik (SMOTE)'`, terdiri dari **1.621 baris** Cluster 0 dan **3.286 baris** Cluster 2).
3. **Mencangkokkan** (*concatenate*) 4.907 baris sintetik tersebut ke **9.988 baris dataset asli yang utuh** (ditandai lewat kolom `Sumber_Data`: `Asli` vs `Sintetik (SMOTE)`).
4. Hasil akhir menghasilkan **14.895 baris** dengan **0 missing values** dan distribusi seimbang sempurna (**4.965 baris** atau **33,33%** per cluster), serta terverifikasi 100% konsisten dengan karakteristik domain masing-masing cluster.

![Perbandingan Sebelum dan Sesudah SMOTE](figures/02_perbandingan_smote.png)

![Number of Data Points per Cluster](figures/03_number_of_data_points_per_cluster.png)

---

## b. Penjelasan Hyperparameter Tuning Optimization dan Model Klasifikasi

Pada notebook terpisah [`klasifikasi_emr.ipynb`](klasifikasi_emr.ipynb), dilakukan pemodelan klasifikasi dengan alur sebagai berikut:

1. **One-Hot Encoding & Pemisahan Fitur/Target:**
   - Fitur input `X`: 6 atribut asli EMR (`diagnosa`, `rumah`, `area`, `tipe`, `institusi`, `biaya berobat`) yang di-*encode* menggunakan `pd.get_dummies(..., dtype=int)` menjadi matriks berdimensi **`(14895, 46)`**. Kolom turunan clustering (`PC1`, `PC2`, `Kelompok_Dokter`, `Kelompok_Biaya`) tidak dimasukkan untuk mencegah *data leakage*.
   - Kelas target `y`: `Cluster_Label` (3 kelas).
2. **Splitting Data Training & Testing (80:20):**
   - Menggunakan `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)`.
   - Data Training (80%): **11.916 baris** (`3.972` per kelas).
   - Data Testing (20%): **2.979 baris** (`993` per kelas).
3. **Algoritma yang Dipilih:** **Random Forest (`RandomForestClassifier`)**
   - Dipilih karena merupakan *ensemble learning* berbasis banyak *decision tree* yang sangat handal pada data tabular kategorikal hasil *One-Hot Encoding*, tahan terhadap *noise*, serta mampu menangkap aturan kombinasi antar-fitur (seperti interaksi `institusi` dan `tipe`) secara alami.
4. **Hyperparameter Tuning Optimization (`GridSearchCV`):**
   - Dilakukan pencarian grid dengan **5-Fold Cross Validation** (`cv=5`, `scoring='accuracy'`) terhadap 162 kombinasi parameter:
     - `n_estimators`: `[50, 100, 150]`
     - `max_depth`: `[5, 10, 15, 20, 25, 30]`
     - `min_samples_split`: `[2, 5, 10]`
     - `min_samples_leaf`: `[1, 2, 4]`
   - **Hyperparameter Terbaik yang Diperoleh:**
     ```python
     {'max_depth': 15, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 50}
     ```
   - **Best 5-Fold Cross Validation Accuracy:** **`1.000000` (100,00%)**.

![Top 10 Feature Importance Random Forest](figures/05_feature_importance.png)

---

## c. Evaluasi Akurasi Model Menggunakan Confusion Matrix

Pengujian model terbaik (`best_rfc`) pada **2.979 data testing** menghasilkan performa sempurna di seluruh metrik evaluasi:

- **Train Accuracy:** `100,00%` (`1.000000`)
- **5-Fold CV Accuracy:** `100,00%` (`1.000000`)
- **Test Accuracy (Total 2.979 baris):** `100,00%` (`1.000000`)
  - Subset Data Asli pada Test Set (`1.998` baris): **`100,00%`**
  - Subset Data Sintetik pada Test Set (`981` baris): **`100,00%`**

| Kelas Target | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Layanan Dasar & Gigi Pemerintah | 1,0000 | 1,0000 | 1,0000 | 993 |
| Layanan Kesehatan Swasta Campuran | 1,0000 | 1,0000 | 1,0000 | 993 |
| Layanan Spesialis Pemerintah | 1,0000 | 1,0000 | 1,0000 | 993 |
| **Accuracy / Macro Avg / Weighted Avg** | **1,0000** | **1,0000** | **1,0000** | **2.979** |

Dari **Confusion Matrix** di bawah, terlihat seluruh diagonal utama bernilai **993** untuk masing-masing dari 3 kelas tanpa ada satupun kesalahan klasifikasi (`0` *false positive* dan `0` *false negative*).

![Confusion Matrix Random Forest](figures/04_confusion_matrix.png)

---

## d. Penjelasan Predict 20 Data Acak & Analisis Overfitting

Dilakukan pengujian prediksi pada **20 record acak** dari `x_test` (`sample(n=20, random_state=42)`) untuk membandingkan `Original Cluster` (label aktual) dengan `Predicted Cluster` (label prediksi model):

- **Hasil:** **20 dari 20 record (100,00%)** terprediksi **Sesuai** dengan kelas aslinya, baik pada record yang berasal dari data **Asli** maupun data **Sintetik (SMOTE)**.
- **Analisis Overfitting:**
  Model **tidak terindikasi mengalami *overfitting*** karena:
  1. Tidak ada kesenjangan (*gap*) antara akurasi data latih (`100,00%`), *5-fold cross-validation* (`100,00%`), dan data uji (`100,00%`).
  2. Ketika diuji khusus pada subset **1.998 data testing asli** (di luar data sintetik), akurasinya tetap **100,00%**.
  3. Grafik *Feature Importance* menunjukkan bahwa **98,09%** kontribusi keputusan berasal dari 5 fitur struktural (`institusi_Swasta`: `0,3257`, `institusi_Pemerintah`: `0,2365`, `tipe_dokter_spesialis`: `0,2202`, `tipe_dokter_umum`: `0,1097`, `tipe_dokter_gigi`: `0,0888`) — sesuai dengan batas pemisahan alami yang dibentuk oleh algoritma K-Means saat clustering.

![Hasil Predict 20 Data Acak](figures/06_predict_20_data_acak.png)

---

## e. Penjelasan Pembuatan Inputan Filter Dinamis

Untuk memastikan model benar-benar mampu menggeneralisasi pada kombinasi input baru di luar data uji statis, dibuat modul **Inputan Filter Dinamis** di bagian akhir [`klasifikasi_emr.ipynb`](klasifikasi_emr.ipynb):

1. **Mekanisme Implementasi:**
   - Dibangun fungsi `prediksi_filter_dinamis(diagnosa, rumah, area, tipe, institusi, biaya_berobat)` yang mengonversi 6 parameter masukan ke format vektor *One-Hot Encoding* 46 kolom (`reindex(columns=X.columns, fill_value=0)`), menjalankan prediksi kelas beserta probabilitas kepercayaan (`predict_proba`), sekaligus memfilter data historis EMR untuk memvisualisasikan sebaran biaya berobat sesuai diagnosa dan institusi yang dipilih.
   - Dibungkus dengan **`ipywidgets.Dropdown`** untuk ke-6 parameter sehingga pengguna dapat mengganti nilai filter secara interaktif langsung di Jupyter Notebook / Google Colab.
2. **Hasil Pengujian 3 Skenario Input Dinamis:**

| Skenario | Diagnosa | Faskes | Area | Tipe Dokter | Institusi | Biaya | Hasil Prediksi (Confidence) |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `Influenza` | `Puskesmas A` | `Wilayah Timur` | `dokter_umum` | `Pemerintah` | `<=500rb` | **Layanan Dasar & Gigi Pemerintah** (`98,76%`) |
| **2** | `Diabetes` | `RS Swasta B` | `Wilayah Barat` | `dokter_spesialis` | `Swasta` | `1.750.001 - 2.000.000` | **Layanan Kesehatan Swasta Campuran** (`98,55%`) |
| **3** | `Asthma` | `RS Pusat` | `Wilayah Pusat` | `dokter_spesialis` | `Pemerintah` | `>2.000.000` | **Layanan Spesialis Pemerintah** (`94,37%`) |

Ketiga skenario menunjukkan bahwa perubahan kombinasi input filter secara tepat mengarahkan prediksi ke masing-masing cluster yang sesuai secara logika domain dengan tingkat keyakinan (`confidence`) tinggi (`94,37%` – `98,76%`).

![Filter Dinamis Skenario 1](figures/07_filter_dinamis_skenario_1.png)

![Filter Dinamis Skenario 2](figures/08_filter_dinamis_skenario_2.png)

![Filter Dinamis Skenario 3](figures/09_filter_dinamis_skenario_3.png)
