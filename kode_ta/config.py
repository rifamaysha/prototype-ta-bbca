"""Path dan parameter yang dipakai bersama oleh semua script."""
from pathlib import Path

_KODE = Path(__file__).resolve().parent
# Data boleh berada di folder yang sama dengan kode, atau satu tingkat di atasnya
# (contoh: scrapping_ta/kode_ta/config.py dengan data di scrapping_ta/).
BASE = _KODE if (_KODE / "bbca_ohlcv_2020_2025.xlsx").exists() else _KODE.parent
DIR_HASIL = BASE / "hasil"
DIR_OUT = BASE / "outputs_final"          # folder baru agar tidak tercampur hasil skenario lama
DIR_MODEL = BASE / "indobert_bbca_sentiment"

FILE_BERITA = BASE / "scraped_berita_bbca_cnbc_bisnis_kontan.xlsx"
FILE_BERITA_SENTIMEN = DIR_HASIL / "berita_bbca_gabungan_sentimen.xlsx"
FILE_OHLCV = BASE / "bbca_ohlcv_2020_2025.xlsx"
FILE_SENTIMEN_HARIAN = DIR_HASIL / "bbca_ohlcv_sentimen_multisumber.csv"
FILE_DATASET_CNBC = BASE / "bbca_ohlcv_sentiment_final.csv"      # dataset jurnal (CNBC)
FILE_DATASET = DIR_OUT / "dataset_model_gabungan.csv"            # dibuat otomatis oleh lstm_utils.muat_dataset()
FILE_LABEL_VALIDASI = BASE / "sampel_validasi_bisnis_kontan.xlsx"
FILE_IHSG = BASE / "ihsg.csv"                                    # data harian ^JKSE (unduh_ihsg.ipynb)

SUMBER = ["cnbc", "bisnis", "kontan"]
SERI = ["gabungan"] + SUMBER

TRAIN_END = "2025-06-30"
VAL_START = "2025-01-01"
TEST_START = "2025-07-01"
LAGS = [1, 2, 3]
ALPHA = 0.05
HORIZON = 5
LOOKBACK = 30
MULAI_DATA = "2021-01-04"   # data 2020 hanya dipakai untuk pemanasan fitur rolling
HALF_LIFE = 3              # half-life peluruhan sentimen (hari bursa), sama dengan jurnal
JAM_CUTOFF = "16:00"       # berita >= jam ini dihitung ke hari bursa berikutnya
# Uji ketahanan: selama pandemi (30 Mar 2020 - 31 Mar 2023) pra-penutupan BEI berakhir pukul 15.00 WIB
JAM_CUTOFF_PANDEMI = "15:00"
AKHIR_JAM_PANDEMI = "2023-04-03"   # jam normal (pra-penutupan 15.50-16.00) berlaku mulai tanggal ini

DIR_HASIL.mkdir(exist_ok=True)
DIR_OUT.mkdir(exist_ok=True)
