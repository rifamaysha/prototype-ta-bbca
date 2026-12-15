"""Jalankan pipeline TA berurutan.

  python jalankan_semua.py            seluruh pipeline, termasuk pelatihan LSTM (lama)
  python jalankan_semua.py --naskah   hanya 08, 09, 10: angka dan grafik naskah dari outputs_final yang sudah ada
                                      (tanpa melatih ulang LSTM, hasil identik di komputer mana pun)

Berhenti di langkah pertama yang gagal. 01_label_sentimen.py dan 03_analisis_lag.py tidak ikut
karena skor IndoBERT sudah ada dan analisis lag utama ada di 08.
"""
import subprocess
import sys
import time
from pathlib import Path

from config import BASE, DIR_OUT, FILE_BERITA_SENTIMEN, FILE_IHSG, FILE_LABEL_VALIDASI, FILE_OHLCV

LANGKAH = [
    ("02_agregasi_harian.py", "Agregasi sentimen harian"),
    ("08_analisis_berita_harga.py", "Analisis berita vs harga (Bab 4 RQ1-RQ2)"),
    ("04_lstm.py", "Pelatihan dan evaluasi LSTM S1/S4/S5/S6"),
    ("06_uji_dm.py", "Uji Diebold-Mariano"),
    ("05_simulasi.py", "Grafik pendukung (tidak dipakai di naskah)"),
    ("07_analisis_tambahan.py", "Newey-West dan validasi label"),
    ("09_eksplorasi_data.py", "Eksplorasi data (Bab 3)"),
    ("10_grafik_ta.py", "Grafik naskah Bab 3 dan Bab 4"),
]
NASKAH = ["08_analisis_berita_harga.py", "09_eksplorasi_data.py", "10_grafik_ta.py"]


def cek_file():
    wajib = [FILE_OHLCV, FILE_IHSG, FILE_BERITA_SENTIMEN, FILE_LABEL_VALIDASI]
    hilang = [f for f in wajib if not f.exists()]
    print(f"Folder data : {BASE}")
    print(f"Folder hasil: {DIR_OUT}")
    if hilang:
        print("\nFile berikut belum ada:")
        for f in hilang:
            print("  -", f)
        sys.exit(1)


def cek_gpu():
    import tensorflow as tf
    gpu = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__} | GPU: {gpu if gpu else 'tidak terdeteksi, memakai CPU'}")


def main():
    cek_file()
    naskah = "--naskah" in sys.argv
    langkah = [x for x in LANGKAH if x[0] in NASKAH] if naskah else LANGKAH
    if naskah:
        wajib = ["final_predictions.csv", "wfv_results.csv", "multi_horizon.csv", "dataset_model_gabungan.csv"]
        kurang = [f for f in wajib if not (DIR_OUT / f).exists()]
        if kurang:
            sys.exit(f"Mode --naskah butuh hasil 04_lstm.py di {DIR_OUT}: {kurang} belum ada.")
    else:
        cek_gpu()
    folder = Path(__file__).resolve().parent
    mulai_total = time.time()
    for script, ket in langkah:
        print(f"\n{'=' * 70}\n{script}: {ket}\n{'=' * 70}")
        mulai = time.time()
        hasil = subprocess.run([sys.executable, str(folder / script)], cwd=folder)
        if hasil.returncode != 0:
            sys.exit(f"\nGagal di {script}. Perbaiki error di atas, lalu jalankan ulang.")
        print(f"[selesai dalam {(time.time() - mulai) / 60:.1f} menit]")
    print(f"\nSemua selesai dalam {(time.time() - mulai_total) / 60:.1f} menit. Hasil di {DIR_OUT}")


if __name__ == "__main__":
    main()
