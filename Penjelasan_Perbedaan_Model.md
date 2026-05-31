# Penjelasan Perbedaan Model Machine Learning: Model Sistem vs. Notebook (`tesAPM.ipynb`)

Dokumen ini menjelaskan secara komprehensif perbedaan antara model Machine Learning yang dikembangkan dalam format eksperimental pada notebook **`ML/tesAPM.ipynb`** dan model yang telah diimplementasikan secara dinamis di dalam **sistem produksi (Flask API & Laravel Web App)**.

---

## 1. Pendahuluan & Persamaan Konseptual

Secara konseptual, kedua model didasarkan pada riset awal yang sama untuk melakukan peramalan (*forecasting*) jumlah transaksi harian pada Bakery. Berikut adalah persamaan dasar dari kedua model:
*   **Algoritma ML**: Keduanya menggunakan **Random Forest Regressor** (`RandomForestRegressor(n_estimators=100, random_state=42)`) dari pustaka `scikit-learn`.
*   **Arsitektur Fitur (Feature Engineering)**: Keduanya menggunakan 5 fitur deret waktu (*time-series*) yang sama:
    1.  `lag_1`: Jumlah transaksi pada 1 hari sebelumnya (H-1).
    2.  `lag_2`: Jumlah transaksi pada 2 hari sebelumnya (H-2).
    3.  `day_of_week`: Hari dalam seminggu (0 = Senin s.d. 6 = Minggu).
    4.  `month`: Bulan berjalan (1 s.d. 12).
    5.  `ma_3` (*Moving Average*): Rata-rata transaksi dari 3 hari terakhir.
*   **Pembagian Data (*Data Splitting*)**: Keduanya membagi dataset dengan proporsi 80% untuk pelatihan (*train*) dan 20% untuk pengujian (*test*) dengan parameter `shuffle=False` karena sifat data yang berupa runtun waktu (*time series*).

Meskipun fondasi teoritisnya sama, **implementasi di sistem nyata memiliki perbedaan arsitektural yang signifikan** demi mendukung kebutuhan otomatisasi, integrasi, dan skalabilitas bisnis.

---

## 2. Tabel Perbandingan Utama

| Aspek Perbandingan | Model Eksperimen (Notebook `tesAPM.ipynb`) | Model Aktif Sistem (Flask API & Laravel) |
| :--- | :--- | :--- |
| **Sumber Data** | Statis, memuat dari file CSV lokal/Colab (`bread basket.csv`). | Dinamis, langsung mengambil transaksi riil dari database (MySQL Laravel). |
| **Karakter Model** | Statis (sekali latih di dalam sel notebook). | Dinamis (dapat dilatih ulang kapan saja melalui mekanisme `/retrain`). |
| **Cakupan Prediksi** | Hanya memprediksi **Total Transaksi Harian** bakery secara global. | **Dual Hierarchy**: Memprediksi **Total Transaksi** sekaligus **20 Produk Terlaris** secara spesifik. |
| **Penanganan Tanggal Kosong** | Tanggal tanpa transaksi dilewati begitu saja (*missing dates* diabaikan). | Kalender di-reindex secara penuh, hari libur/tanpa transaksi diisi `0` agar perhitungan lag valid. |
| **Metode Forecasting** | Satu hari ke depan (*one-step prediction*) berdasarkan data uji tetap. | *Rolling/Recursive Forecast* hingga 30 hari ke depan (default: 7 hari/1 minggu). |
| **Penyimpanan State** | Tidak ada penyimpanan *state*. Hanya variabel di memori *kernel* Jupyter. | Menyimpan data 5 hari terakhir (`last_state.pkl`) di *disk* sebagai acuan fitur *rolling forecast* instan. |
| **Aksesibilitas & Interface** | Terisolasi di Jupyter/Google Colab, hanya dapat diakses oleh Data Scientist. | Terbuka sebagai **REST API** yang diintegrasikan langsung ke dashboard admin Laravel (dilengkapi grafik interaktif). |

---

## 3. Analisis Perbedaan Mendalam

### A. Sumber Data & Pelatihan Ulang Dinamis (*Dynamic Retraining*)
*   **Di Notebook**: Data yang digunakan bersifat statis. Model dilatih sekali menggunakan data historis lama (tahun 2016-2017) dan tidak akan diperbarui kecuali ada seseorang yang menjalankan ulang kode notebook secara manual dengan CSV baru.
*   **Di Sistem**: Terkoneksi dengan ekosistem aplikasi kasir. Setiap kali transaksi baru disimpan oleh kasir di Laravel, data tersebut masuk ke database MySQL. Sistem menyediakan endpoint **`POST /retrain`** di Flask yang menerima data transaksi terbaru dari Laravel, memprosesnya secara instan, dan melatih ulang model secara otomatis di latar belakang (misalnya dijadwalkan setiap pukul 02:00 dini hari).

### B. Granularitas Peramalan: Model Total vs. Per-Produk
*   **Di Notebook**: Analisis dibatasi pada agregasi total transaksi harian bakery. Model tidak mengetahui produk apa saja yang menyumbang transaksi tersebut.
*   **Di Sistem**: Selain model total (`model.pkl`), sistem secara otomatis menyaring **20 produk dengan penjualan tertinggi** (misalnya *Bread*, *Coffee*, *Tea*, dll.) dan membuatkan **model khusus terpisah untuk masing-masing produk** (`models/products/<item_slug>.pkl`). Ini memberikan kemampuan luar biasa bagi pemilik toko untuk memprediksi stok bahan baku spesifik tiap produk secara presisi demi menekan *waste*.

### C. Penanganan Tanggal Kosong (*Time-Series Gap Handling*)
*   **Di Notebook**: Proses *group by* harian langsung dihitung dari data transaksi yang ada. Jika toko tutup pada hari tertentu (misal tanggal merah atau libur nasional), tanggal tersebut tidak akan muncul di baris DataFrame. Akibatnya, `lag_1` (yang seharusnya merepresentasikan kemarin) justru mengambil data dari beberapa hari lalu sebelum libur. Hal ini merusak validitas matematis model runtun waktu.
*   **Di Sistem**: Pada file `retrain.py`, fungsi `_build_daily_features` menerapkan rekonstruksi deret waktu yang ketat:
    ```python
    # Buat rentang tanggal kalender penuh tanpa celah
    full_range = pd.date_range(start=daily.index.min(), end=daily.index.max(), freq='D')
    # Re-index dan isi hari kosong transaksi dengan nilai 0
    daily = daily.reindex(full_range, fill_value=0)
    ```
    Hari-hari yang kosong diisi dengan transaksi bernilai `0`. Fitur `lag_1`, `lag_2`, dan `ma_3` tetap terhitung secara akurat berdasarkan kalender nyata.

### D. Mekanisme Peramalan Runtun (*Rolling Forecast*)
*   **Di Notebook**: Pengujian model hanya dilakukan pada data *test set* statis yang sudah ada. Model tidak dipersiapkan untuk memproyeksikan beberapa hari ke depan tanpa adanya data input manual yang lengkap.
*   **Di Sistem**: Mengimplementasikan algoritma **Recursive/Rolling Forecasting** (`_rolling_predict` pada `predict.py`).
    1.  Sistem membaca data 5 hari terakhir yang disimpan sebagai *state* (`last_state.pkl`).
    2.  Prediksi hari ke-1 dihitung.
    3.  Hasil prediksi hari ke-1 dimasukkan ke dalam riwayat data (*history state*) untuk bertindak sebagai `lag_1` pada hari ke-2.
    4.  Proses diulang secara rekursif hingga 7 hari ke depan (atau hingga maksimal 30 hari).
    Hal ini memungkinkan sistem menyajikan grafik tren penjualan 1 minggu ke depan secara otomatis setiap hari.

### E. Penyimpanan State & Evaluasi Mandiri
*   **Di Notebook**: Metrik evaluasi dicetak langsung di layar (MAE: `13.018`, RMSE: `17.569`, $R^2$: `0.791`) dan plot visual digambar menggunakan `matplotlib`.
*   **Di Sistem**: Hasil evaluasi model (MAE, RMSE, $R^2$) disimpan ke dalam file biner `metrics.pkl` setiap kali proses retraining selesai. Nilai ini diekspos melalui API endpoint **`GET /metrics`**. Flask juga memiliki logika bawaan untuk menginterpretasikan nilai kesalahan tersebut secara mandiri (misal: jika MAE < 10 diartikan "Sangat Baik", jika $R^2$ > 0.8 diartikan "Sangat Baik"), yang kemudian ditampilkan dengan label indikator warna pada dashboard admin Laravel.

---

## 4. Integrasi dengan Web Application (Laravel)

Perbedaan paling krusial adalah bagaimana model ini hidup berdampingan dengan sistem web utama:

```
[ Laravel Web App (Dashboard) ] <--- HTTP API ---> [ Flask ML Server ]
              |                                            |
              v                                            v
     [ Database MySQL ] ---- Send JSON (Retrain) ----> [ models/*.pkl ]
```

1.  **Dashboard Utama**: Laravel menampilkan grafik perbandingan transaksi riil dan hasil prediksi mingguan yang ditarik dari Flask API (`/predict/weekly` dan `/predict/weekly/produk`).
2.  **Manajemen Stok**: Prediksi per-produk digunakan untuk membantu memprediksi persediaan bahan di masa mendatang.
3.  **Halaman Retrain**: Menyediakan tombol sekali-klik bagi admin untuk memicu retraining manual di sisi Flask jika dirasa performa model mulai menurun (*model drift*).

---

## 5. Kesimpulan

Jupyter Notebook (`tesAPM.ipynb`) bertindak sebagai **laboratorium eksperimen** tempat kelayakan algoritma diuji dan dibuktikan. Sedangkan sistem aktif (Flask & Laravel) adalah **aplikasi industri** sesungguhnya yang telah ditransformasikan agar mandiri, tangguh terhadap anomali data (seperti tanggal kosong), mampu memahami performa per-produk, dan siap menyajikan data prediksi secara interaktif untuk mendukung pengambilan keputusan bisnis sehari-hari.
