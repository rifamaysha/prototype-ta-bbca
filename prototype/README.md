# Prototype Streamlit

Lima halaman:

| Halaman | Isi | Sumber data |
|---|---|---|
| Beranda | Ringkasan penelitian, rumusan masalah, alur | `data/harian.csv`, `data/meta.json` |
| Berita & Sentimen | Harga BBCA, skor harian, `S_decay`, dan daftar artikel per hari informasi τ | `data/berita.csv`, `data/harian.csv` |
| Coba IndoBERT | Klasifikasi teks baru + validasi skor (Pengujian 1) | model IndoBERT, `data/validasi_*.csv` |
| Berita & Harga | RM1 (korelasi lag, jam terbit) dan RM2 (hari berita vs tanpa berita) | `data/rq1_*.csv`, `data/rq2_*.csv` |
| Prediksi LSTM | RM3 (uji akhir, WFV, Diebold–Mariano) dan RM4 (error per hari) | `data/prediksi_uji.csv`, `data/metrik_uji.csv`, `data/wfv_*.csv`, `data/dm.csv`, `data/error_hari_berita.csv` |

Semua file di `data/` dibuat oleh `siapkan_data.py` dari `../outputs_final/` dan
`../hasil/berita_bbca_gabungan_sentimen.xlsx`. Angka diambil apa adanya; hanya nama skenario yang disesuaikan
dengan naskah. Isi lengkap artikel tidak disalin, hanya tanggal, judul, tautan, label, dan skor.

## Struktur

```
app.py              navigasi dan bar atas
ui.py               warna, huruf, komponen (kartu, tabel, catatan)
data.py             pemuat data
views/              satu file per halaman
data/               data ringkas hasil siapkan_data.py
assets/             logo Telkom University
static/fonts/       Poppins dan Questrial (SIL Open Font License)
.streamlit/         tema
```

## Menghubungkan model IndoBERT

1. Buat akun di https://huggingface.co, lalu buat model repository, misalnya `rifamayshakori/indobert-bbca-sentimen`.
2. Unggah isi folder `indobert_bbca_sentiment/` (config.json, model.safetensors atau pytorch_model.bin,
   tokenizer, vocab):
   ```bash
   pip install -U huggingface_hub
   huggingface-cli login
   huggingface-cli upload rifamayshakori/indobert-bbca-sentimen ./indobert_bbca_sentiment .
   ```
3. Di Streamlit Cloud: *App settings → Secrets*, isi:
   ```toml
   MODEL_ID = "rifamayshakori/indobert-bbca-sentimen"
   # HF_TOKEN = "hf_..."   # hanya jika repository model dibuat private
   ```

Tanpa model, halaman lain tetap berjalan; halaman *Coba IndoBERT* menampilkan petunjuk ini.

## Deploy ke Streamlit Community Cloud

1. Unggah repositori ke GitHub.
2. Buka https://share.streamlit.io → *Create app* → pilih repositori, branch `main`,
   *Main file path* `prototype/app.py`.
3. Isi Secrets seperti di atas, lalu *Deploy*. `requirements.txt` di folder `prototype/` dipakai otomatis.
