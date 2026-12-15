"""Fungsi bersama untuk pemodelan LSTM: data, fitur, skenario, training, dan metrik."""
import json
import random
import warnings
from math import sqrt

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.keras.backend as K
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from config import (DIR_OUT, FILE_DATASET, FILE_IHSG, FILE_SENTIMEN_HARIAN, HALF_LIFE, HORIZON,
                    LOOKBACK, MULAI_DATA)

warnings.filterwarnings("ignore")

EPOCHS = 100
PATIENCE = 10
FINAL_SEEDS = [42, 123, 2024]
WFV_SEED = 42                     # dipakai 05_simulasi.py
WFV_SEEDS = [42, 123, 2024]       # walk-forward: 3 seed, prediksi di-ensemble
FOLDS = [  # (akhir data latih, awal uji, akhir uji)
    ("2022-06-30", "2022-07-01", "2022-12-31"),
    ("2022-12-31", "2023-01-01", "2023-06-30"),
    ("2023-06-30", "2023-07-01", "2023-12-31"),
    ("2023-12-31", "2024-01-01", "2024-06-30"),
    ("2024-06-30", "2024-07-01", "2024-12-31"),
    ("2024-12-31", "2025-01-01", "2025-06-30"),
]
FILE_HP = DIR_OUT / "hp_terpilih.json"

FITUR_DASAR = ["open", "high", "low", "close", "volume", "dow_sin", "dow_cos", "month_sin",
               "month_cos", "report_season", "window_dressing", "roll_vol20"]
FITUR_SENTIMEN = ["S_decay", "has_news"]          # dari berita gabungan CNBC + Bisnis + Kontan
FITUR_IHSG = ["ret_ihsg", "ret_ihsg_roll5"]

# Desain faktorial 2x2: (tanpa/dengan sentimen) x (tanpa/dengan IHSG)
SKENARIO = {
    "S1": ("Baseline", FITUR_DASAR),
    "S4": ("Hybrid sentimen decay", FITUR_DASAR + FITUR_SENTIMEN),
    "S5": ("Baseline + IHSG", FITUR_DASAR + FITUR_IHSG),
    "S6": ("IHSG + sentimen decay", FITUR_DASAR + FITUR_IHSG + FITUR_SENTIMEN),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def hitung_decay(skor, half_life=HALF_LIFE):
    """D_t = S_t bila ada berita hari t, selain itu D_t = 0.5^(1/H) * D_{t-1}.
    Dihitung maju (hanya memakai masa lalu), sehingga tidak ada kebocoran data."""
    lam = 0.5 ** (1.0 / half_life)
    hasil, d = np.zeros(len(skor)), 0.0
    for i, v in enumerate(np.asarray(skor, float)):
        d = v if not np.isnan(v) else lam * d
        hasil[i] = d
    return hasil


def tambah_ihsg(df):
    """Return IHSG harian dari file lokal. Program berhenti bila file tidak ada,
    supaya S5/S6 tidak diam-diam berubah menjadi S1."""
    if not FILE_IHSG.exists():
        raise FileNotFoundError(f"{FILE_IHSG} tidak ditemukan. Jalankan unduh_ihsg.ipynb lalu simpan "
                                "ihsg.csv di folder yang sama dengan config.py.")
    ih = pd.read_csv(FILE_IHSG, usecols=["tanggal", "close"]).rename(columns={"close": "ihsg"})
    ih["tanggal"] = pd.to_datetime(ih["tanggal"]).dt.normalize()
    df = df.merge(ih.drop_duplicates("tanggal"), on="tanggal", how="left")
    n_kosong = int(df["ihsg"].isna().sum())
    if n_kosong > 10:
        raise ValueError(f"{n_kosong} hari bursa BBCA tidak punya data IHSG. Periksa ihsg.csv.")
    if n_kosong:
        print(f"IHSG: {n_kosong} hari kosong diisi forward-fill")
    df["ihsg"] = df["ihsg"].ffill()
    df["ret_ihsg"] = df["ihsg"].pct_change().fillna(0.0)
    df["ret_ihsg_roll5"] = df["ret_ihsg"].rolling(5, min_periods=1).mean()
    return df


def muat_dataset(simpan=True):
    """Harga BBCA + sentimen gabungan + IHSG. Sumber: output 02_agregasi_harian.py dan ihsg.csv."""
    df = pd.read_csv(FILE_SENTIMEN_HARIAN).rename(columns={"Date": "tanggal"})
    df.columns = df.columns.str.strip()
    df["tanggal"] = pd.to_datetime(df["tanggal"]).dt.normalize()
    df = df.drop_duplicates("tanggal").sort_values("tanggal").reset_index(drop=True)
    df["return"] = df["close"].pct_change()

    dow = df["tanggal"].dt.dayofweek
    bulan = df["tanggal"].dt.month
    df["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 5)
    df["month_sin"] = np.sin(2 * np.pi * bulan / 12)
    df["month_cos"] = np.cos(2 * np.pi * bulan / 12)
    df["report_season"] = bulan.isin([3, 4, 7, 10]).astype(int)
    sisa_hari = df.groupby(df["tanggal"].dt.to_period("M")).cumcount(ascending=False)
    df["window_dressing"] = (sisa_hari < 5).astype(int)
    df["roll_vol20"] = df["return"].rolling(20, min_periods=5).std()

    # Sentimen gabungan: skor harian hanya ada pada hari berberita (kosong = tidak ada berita)
    df["n_gabungan"] = df["n_gabungan"].fillna(0).astype(int)
    df.loc[df["n_gabungan"] == 0, "sent_gabungan"] = np.nan
    df["has_news"] = (df["n_gabungan"] > 0).astype(int)
    df["S_decay"] = hitung_decay(df["sent_gabungan"].values)

    df = tambah_ihsg(df)

    # Data 2020 hanya untuk pemanasan rolling (berita mulai Jan 2021)
    df = df[df["tanggal"] >= pd.Timestamp(MULAI_DATA)].reset_index(drop=True)
    kolom = FITUR_DASAR + FITUR_SENTIMEN + FITUR_IHSG
    df[kolom] = df[kolom].astype(float)
    if df[kolom].isna().any().any():
        kosong = df[kolom].isna().sum()
        raise ValueError(f"Masih ada nilai kosong di fitur:\n{kosong[kosong > 0]}")
    if simpan:
        df.to_csv(FILE_DATASET, index=False)
    return df


def hp_default():
    return {"u1": 128, "u2": 64, "dropout": 0.2, "lr": 0.001, "loss": "mse", "batch": 32}


def baca_hp():
    return json.load(open(FILE_HP)) if FILE_HP.exists() else hp_default()


def build_lstm(n_fitur, seed, hp):
    set_seed(seed)
    model = Sequential([
        Input((None, n_fitur)),
        LSTM(hp["u1"], return_sequences=True),
        Dropout(hp["dropout"]),
        LSTM(hp["u2"]),
        Dropout(hp["dropout"]),
        Dense(1),
    ])
    model.compile(Adam(hp["lr"]), hp["loss"])
    return model


def latih_model(X, y, seed, hp):
    """Target di-standarisasi, 15% data terakhir dipakai untuk early stopping."""
    scaler_y = StandardScaler().fit(y.reshape(-1, 1))
    ys = scaler_y.transform(y.reshape(-1, 1)).ravel()
    cut = int(len(X) * 0.85)
    model = build_lstm(X.shape[2], seed, hp)
    es = EarlyStopping("val_loss", patience=PATIENCE, restore_best_weights=True)
    model.fit(X[:cut], ys[:cut], validation_data=(X[cut:], ys[cut:]), epochs=EPOCHS,
              batch_size=hp["batch"], callbacks=[es], verbose=0)
    return model, scaler_y


def prediksi_return(model, scaler_y, X):
    return scaler_y.inverse_transform(model.predict(X, verbose=0).reshape(-1, 1)).ravel()


def metrik(aktual, prediksi, harga_awal):
    """Error harga (Rp), error return, dan arah. Tidak ada 'Akurasi = 100 - MAPE'."""
    aktual, prediksi, harga_awal = (np.asarray(x, float) for x in (aktual, prediksi, harga_awal))
    e = aktual - prediksi
    ret_akt, ret_pred = aktual / harga_awal - 1, prediksi / harga_awal - 1
    bergerak = ret_akt != 0                      # hari dengan return nol tidak dihitung di DA
    arah = np.mean(np.sign(ret_pred[bergerak]) == np.sign(ret_akt[bergerak])) * 100
    return {"MAE": float(np.mean(np.abs(e))),
            "RMSE": float(sqrt(np.mean(e ** 2))),
            "MAPE": float(np.mean(np.abs(e / aktual)) * 100),
            "TAE": float(np.sum(np.abs(e))),
            "Bias": float(np.mean(e)),
            "MAE_return_pct": float(np.mean(np.abs(ret_akt - ret_pred)) * 100),
            "R2": r2_score(aktual, prediksi),
            "DirAcc": float(arah)}


def buat_window(df, F, L, h):
    """X = fitur L hari terakhir, y = return t -> t+h, harga awal = close hari t."""
    close = df["close"].values
    ret = df["close"].shift(-h).values / close - 1
    idx = np.arange(L - 1, len(df) - h)
    X = np.array([F[i - L + 1:i + 1] for i in idx])
    return X, ret[idx], close[idx], pd.to_datetime(df["tanggal"].values[idx + h])


def filter_periode(awal, akhir=None):
    a = pd.Timestamp(awal)
    if akhir is None:
        return lambda td: td > a
    b = pd.Timestamp(akhir)
    return lambda td: (td >= a) & (td <= b)


def run_split(df, fitur, train_end, pilih_uji, seed, hp, L=LOOKBACK, h=HORIZON, kembalikan_model=False):
    """Scaler di-fit pada data latih saja. Prediksi return lalu diubah ke harga."""
    latih = df["tanggal"] <= pd.Timestamp(train_end)
    scaler_x = MinMaxScaler().fit(df.loc[latih, fitur].values)
    F = np.nan_to_num(scaler_x.transform(df[fitur].values), nan=0.0)
    X, y, harga_awal, tgl_target = buat_window(df, F, L, h)
    tr = tgl_target <= pd.Timestamp(train_end)
    te = pilih_uji(tgl_target)
    if te.sum() == 0:
        return None

    model, scaler_y = latih_model(X[tr], y[tr], seed, hp)
    ret_pred = prediksi_return(model, scaler_y, X[te])
    aktual = harga_awal[te] * (1 + y[te])
    prediksi = harga_awal[te] * (1 + ret_pred)
    if kembalikan_model:
        return model, scaler_y, X[te], aktual, harga_awal[te]
    K.clear_session()
    return tgl_target[te], aktual, prediksi, harga_awal[te]


def metrik_naif(df, pilih_uji, L=LOOKBACK, h=HORIZON):
    """Random walk: harga t+h diprediksi sama dengan harga t."""
    close = df["close"].values
    idx = np.arange(L - 1, len(df) - h)
    tgl_target = pd.to_datetime(df["tanggal"].values[idx + h])
    m = np.asarray(pilih_uji(tgl_target))
    if not m.any():
        return None
    ret = df["close"].shift(-h).values / close - 1
    awal = close[idx][m]
    return metrik(awal * (1 + ret[idx][m]), awal, awal)
