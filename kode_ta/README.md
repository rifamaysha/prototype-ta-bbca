# Prediksi Harga Saham BBCA dengan LSTM dan Sentimen Berita (IndoBERT)

Kode tugas akhir. Sentimen berita CNBC Indonesia, Bisnis.com, dan Kontan digabung menjadi satu
seri harian, lalu dipakai bersama harga BBCA dan return IHSG untuk memprediksi harga penutupan
5 hari bursa ke depan (t+5) dengan LSTM.

## Desain eksperimen (versi final)

|                     | tanpa IHSG | dengan IHSG |
|---------------------|------------|-------------|
| **tanpa sentimen**  | S1         | S5          |
| **dengan sentimen** | S4         | S6          |

| Kode | Fitur tambahan di atas 12 fitur harga + musiman |
|---|---|
| S1 | - (baseline) |
| S4 | `S_decay` (half-life 3 hari bursa) + `has_news`, dari berita gabungan |
| S5 | `ret_ihsg`, `ret_ihsg_roll5` |
| S6 | `ret_ihsg`, `ret_ihsg_roll5`, `S_decay`, `has_news` |
| RW | random walk (harga t+5 = harga t), garis acuan opsional |

Ketetapan: horizon t+5; data 4 Jan 2021 - 30 Des 2025; latih s.d. 30 Jun 2025, uji Jul-Des 2025;
WFV 6 fold; hyperparameter tetap dari jurnal (LSTM 128-64, dropout 0,2, Adam 1e-3, batch 32),
tanpa tuning ulang; IndoBERT tidak dilatih ulang; harga = harga adjusted.

## Cara menjalankan

Letakkan folder kode di dalam folder data (contoh `scrapping_ta/kode_ta/`) atau sejajar dengan file data;
`config.py` mendeteksi lokasinya otomatis. Lalu, dari folder kode:

```
pip install -r requirements.txt
python jalankan_semua.py
```

Hasil tersimpan di `outputs_final/` (folder lama `outputs_multisumber/` tidak dipakai lagi).

### Hanya angka dan grafik naskah (disarankan, < 1 menit)

```
python jalankan_semua.py --naskah
```

Menjalankan `08`, `09`, `10` saja dari `outputs_final` resmi, tanpa melatih ulang LSTM. Ketiganya deterministik,
jadi angka dan grafik naskah sama persis di komputer mana pun. Grafik ada di `outputs_final/grafik_ta/`;
salin semua `ta_*.png` ke folder Overleaf (menimpa yang lama). Jangan jalankan ulang `04_lstm.py` kecuali memang
ingin eksperimen baru: TensorFlow di CPU tidak deterministik, sehingga angka desimal dapat bergeser.

## Urutan menjalankan (manual)

| Script | Isi | Output utama |
|---|---|---|
| `unduh_ihsg.ipynb` | Unduh IHSG harian (sekali saja, di Colab) | `ihsg.csv` |
| `01_label_sentimen.py` | Label sentimen semua berita (tidak perlu dijalankan ulang) | `hasil/berita_bbca_gabungan_sentimen.xlsx` |
| `02_agregasi_harian.py` | Skor sentimen per hari bursa (cut-off 16:00 WIB) | `hasil/bbca_ohlcv_sentimen_multisumber.csv` |
| `08_analisis_berita_harga.py` | **Profil korpus (Bab 3) dan Bab 4 RQ1-RQ2**: korelasi lag -2..3, jam terbit, uji ketahanan jam penutupan masa pandemi, hari berita vs tanpa berita | `outputs_final/analisis_berita_harga/` |
| `03_analisis_lag.py` | Korelasi lag versi ffill+roll3 (pelengkap) | `lag_analysis_results_multisumber.csv` |
| `04_lstm.py` | WFV, error per horizon, uji final, error hari berita, feature importance | `wfv_summary.csv`, `final_test_results.csv`, `error_hari_berita.csv` |
| `06_uji_dm.py` | Uji Diebold-Mariano dan tabel perbandingan | `tabel_perbandingan_skenario.csv` |
| `05_simulasi.py` | Grafik pendukung (tidak dipakai di naskah) | grafik |
| `07_analisis_tambahan.py` | Newey-West dan validasi label Bisnis/Kontan | `validasi_indobert_bisnis_kontan.csv` |
| `09_eksplorasi_data.py` | **Bab 3 Eksplorasi Data**: statistik harga, ACF, teks CNBC, label manual, jam terbit | `outputs_final/eksplorasi_data/` |
| `10_grafik_ta.py` | Semua grafik data Bab 3 dan Bab 4 (gaya naskah) | `outputs_final/grafik_ta/` |

Dataset model (`outputs_final/dataset_model_gabungan.csv`) dibuat otomatis oleh
`lstm_utils.muat_dataset()` setiap kali `04_lstm.py` dijalankan.

## File yang harus ada di folder ini

- `bbca_ohlcv_2020_2025.xlsx`, `ihsg.csv`, `sampel_validasi_bisnis_kontan.xlsx`
- `hasil/berita_bbca_gabungan_sentimen.xlsx`
- `bbca_ohlcv_sentiment_final.csv` (hanya untuk `03_analisis_lag.py`)

Jika `ihsg.csv` tidak ada, `04_lstm.py` berhenti dengan pesan error (fitur IHSG tidak lagi diisi 0).

## Metrik

MAE (utama), RMSE, MAPE, TAE (total absolute error), bias, MAE return, R2, directional accuracy
(hari dengan return nol tidak dihitung). Selisih = harga aktual - harga prediksi (Rp).
"Akurasi = 100 - MAPE" tidak dipakai.

## Library

```
pip install pandas numpy scipy scikit-learn statsmodels matplotlib openpyxl tensorflow
pip install torch transformers   # hanya untuk 01_label_sentimen.py
```
