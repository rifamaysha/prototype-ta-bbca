# Prediksi Harga Saham Blue-Chip Indonesia menggunakan Model LSTM dengan Integrasi Sentimen Berita Keuangan Berbasis IndoBERT

Tugas Akhir S1 Sains Data, Fakultas Informatika, Telkom University
Rifa Mayshakori (103052300087) · Pembimbing: Dr. Putu Harry Gunawan, S.Si., M.Si., M.Sc.

**Prototype:** https://prototype-ta-rifamayshakori.streamlit.app/

## Ringkasan

Skor sentimen berita BBCA dari CNBC Indonesia, Bisnis.com, dan Kontan dihitung dengan IndoBERT
(indolem/indobert-base-uncased, di-fine-tune pada 514 artikel CNBC berlabel manual), diselaraskan ke hari
bursa dengan batas 16.00 WIB, lalu dipakai untuk:

1. menganalisis hubungan sentimen dengan return BBCA pada lag −2 sampai 3 dan menurut jam terbit (RM1);
2. membandingkan hari dengan dan tanpa berita (RM2);
3. membandingkan error empat skenario LSTM (S1–S4, desain faktorial sentimen × IHSG) dengan random walk
   untuk prediksi harga penutupan t+5 (RM3);
4. membandingkan error prediksi pada hari asal yang memiliki dan tidak memiliki berita (RM4).

Data: 4 Jan 2021 – 30 Des 2025 (1.205 hari bursa, 3.249 artikel relevan). Data latih sampai 30 Jun 2025,
uji akhir Jul–Des 2025, walk-forward validation 6 fold.

## Isi repositori

| Folder | Isi |
|---|---|
| `kode_ta/` | Kode penelitian (pelabelan sentimen, agregasi harian, analisis RM1–RM2, LSTM, uji Diebold–Mariano, grafik). Lihat `kode_ta/README.md`. |
| `outputs_final/` | Hasil resmi yang dipakai di naskah (CSV dan grafik). |
| `prototype/` | Aplikasi Streamlit yang menampilkan hasil di atas tanpa melatih ulang model. |

Penamaan skenario di kode berbeda dengan naskah: kode `S1, S4, S5, S6` = naskah `S1, S2, S3, S4`.
Prototype sudah memakai penamaan naskah.

Yang tidak diunggah: isi lengkap artikel berita (hak cipta media), data mentah hasil scraping, dan bobot model
IndoBERT (diunggah terpisah ke Hugging Face Hub).

## Menjalankan prototype di komputer sendiri

```bash
cd prototype
pip install -r requirements.txt
streamlit run app.py
```

Halaman *Coba IndoBERT* memakai folder `indobert_bbca_sentiment/` bila folder itu diletakkan sejajar dengan
folder `prototype/`, atau model di Hugging Face Hub bila `MODEL_ID` diisi (lihat `prototype/README.md`).

Prototype ini untuk keperluan penelitian dan bukan rekomendasi investasi.
