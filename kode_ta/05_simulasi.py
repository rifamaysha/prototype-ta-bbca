"""
Simulasi dan grafik pendukung (dijalankan setelah 04_lstm.py):
- backtest 5 hari dari setiap hari bursa di periode uji (model S4)
- simulasi 5 hari setelah data terakhir (tanpa metrik)
- grafik pembagian data, prediksi validasi + uji, dan return BBCA vs IHSG
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow.keras.backend as K
from scipy import stats
from sklearn.preprocessing import MinMaxScaler

from config import DIR_OUT, LOOKBACK, TEST_START, TRAIN_END, VAL_START
from lstm_utils import (FINAL_SEEDS, SKENARIO, baca_hp, filter_periode, latih_model, muat_dataset,
                        prediksi_return, run_split)

L = LOOKBACK


def skala_fitur(df, fitur, batas_latih):
    scaler = MinMaxScaler().fit(df.loc[df.index <= batas_latih, fitur].values)
    return np.nan_to_num(scaler.transform(df[fitur].values), nan=0.0)


def data_latih(df, F, h, syarat):
    close = df["close"].values
    ret = df["close"].shift(-h).values / close - 1
    idx = [i for i in range(L - 1, len(df) - h) if syarat(i)]
    return np.array([F[i - L + 1:i + 1] for i in idx]), ret[idx]


def backtest(df, hp):
    fitur = SKENARIO["S4"][1]
    batas = df.index[df["tanggal"] <= pd.Timestamp(TRAIN_END)].max()
    F = skala_fitur(df, fitur, batas)
    close = df["close"].values
    tgl = df["tanggal"]
    origins = [i for i in range(L - 1, len(df) - 5) if tgl.iloc[i] > pd.Timestamp(TRAIN_END)]
    Xo = np.array([F[i - L + 1:i + 1] for i in origins])
    print(f"Backtest: {len(origins)} titik awal")

    jalur = np.zeros((len(origins), 5))
    for h in range(1, 6):
        X, y = data_latih(df, F, h, lambda i: tgl.iloc[i + h] <= pd.Timestamp(TRAIN_END))
        model, scaler_y = latih_model(X, y, 42, hp)
        jalur[:, h - 1] = close[origins] * (1 + prediksi_return(model, scaler_y, Xo))
        K.clear_session()

    aktual = np.array([[close[i + h] for h in range(1, 6)] for i in origins])
    naif = np.repeat(close[origins].reshape(-1, 1), 5, axis=1)
    err = np.abs(jalur - aktual) / aktual * 100
    err_naif = np.abs(naif - aktual) / aktual * 100

    rows = []
    for h in range(5):
        em, en = err[:, h].mean(), err_naif[:, h].mean()
        rows.append({"hari_ke": h + 1, "error_model_%": round(em, 2),
                     "error_naif_%": round(en, 2), "model_lebih_baik": bool(em < en)})
        print(f"  t+{h + 1}: model {em:.2f}%  naif {en:.2f}%")
    pd.DataFrame(rows).to_csv(DIR_OUT / "simulasi_backtest.csv", index=False)
    print(f"  rata-rata: model {err.mean():.2f}%  naif {err_naif.mean():.2f}%")

    rata = err.mean(axis=1)
    contoh = {"Terbaik": int(np.argmin(rata)), "Median": int(np.argsort(rata)[len(rata) // 2]),
              "Terburuk": int(np.argmax(rata))}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (judul, j) in zip(axes, contoh.items()):
        i = origins[j]
        hari = [tgl.iloc[i + k] for k in range(6)]
        ax.plot(hari, [close[i]] + list(aktual[j]), "o-", color="black", lw=2, label="Aktual")
        ax.plot(hari, [close[i]] + list(jalur[j]), "o--", color="#e67e22", lw=2, label="Simulasi")
        ax.set_title(f"{judul}: {tgl.iloc[i].date()} (error {rata[j]:.2f}%)")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(DIR_OUT / "simulasi_backtest.png", dpi=150)
    plt.close()


def simulasi_ke_depan(df, hp):
    akhir = len(df) - 1
    tgl_akhir, close_akhir = df["tanggal"].iloc[-1], df["close"].iloc[-1]
    hari = pd.bdate_range(tgl_akhir + pd.Timedelta(days=1), periods=5)
    rows = []
    for k in ["S1", "S4"]:
        fitur = SKENARIO[k][1]
        F = skala_fitur(df, fitur, akhir)
        X_akhir = F[akhir - L + 1:akhir + 1].reshape(1, L, -1)
        for h in range(1, 6):
            X, y = data_latih(df, F, h, lambda i: i <= akhir - h)
            model, scaler_y = latih_model(X, y, 42, hp)
            pred = close_akhir * (1 + prediksi_return(model, scaler_y, X_akhir)[0])
            K.clear_session()
            rows.append({"tanggal": hari[h - 1].date(), "hari_ke": h, "skenario": k,
                         "prediksi_close": round(pred, 1),
                         "perubahan_%": round((pred / close_akhir - 1) * 100, 2)})
    sim = pd.DataFrame(rows)
    sim.to_csv(DIR_OUT / "simulasi_1minggu.csv", index=False)
    print(f"\nSimulasi setelah {tgl_akhir.date()} (close Rp{close_akhir:,.0f}):")
    print(sim.pivot(index="tanggal", columns="skenario", values="prediksi_close").to_string())

    plt.figure(figsize=(11, 5))
    hist = df.tail(25)
    plt.plot(hist["tanggal"], hist["close"], color="black", lw=2, label="Historis")
    for k, c in [("S1", "#3498db"), ("S4", "#2ecc71")]:
        s = sim[sim["skenario"] == k]
        plt.plot([tgl_akhir] + list(pd.to_datetime(s["tanggal"])), [close_akhir] + list(s["prediksi_close"]),
                 "o--", color=c, label=f"Simulasi {k}")
    plt.axvline(tgl_akhir, color="gray", ls=":")
    plt.ylabel("Close (Rp)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(DIR_OUT / "simulasi_1minggu.png", dpi=150)
    plt.close()


def plot_split(df):
    val, test = pd.Timestamp(VAL_START), pd.Timestamp(TEST_START)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    bagian = [(df.tanggal.min(), val, "#3b6ea5", "Train"), (val, test, "#e0a63c", "Validasi (fold 6 WFV)"),
              (test, df.tanggal.max(), "#c0392b", "Test")]
    for a, b, warna, nama in bagian:
        ax.axvspan(a, b, color=warna, alpha=0.12)
        m = (df.tanggal >= a) & (df.tanggal <= b)
        ax.plot(df.tanggal[m], df.close[m], color=warna, lw=1.5, label=nama)
    ax.set_ylabel("Close BBCA (Rp)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(DIR_OUT / "split_visualization.png", dpi=150)
    plt.close()


def plot_val_test(df, hp, k="S4"):
    pilih_val = filter_periode("2025-01-01", "2025-06-30")
    hasil = [run_split(df, SKENARIO[k][1], "2024-12-31", pilih_val, s, hp) for s in FINAL_SEEDS]
    tgl_v, akt_v = hasil[0][0], hasil[0][1]
    pred_v = np.mean([h[2] for h in hasil], axis=0)

    fp = pd.read_csv(DIR_OUT / "final_predictions.csv", parse_dates=["tanggal"])
    tgl_t, akt_t, pred_t = fp["tanggal"], fp["y_true"].values, fp[f"pred_{k}"].values

    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.plot(tgl_v, akt_v, "-o", color="#333", ms=3, lw=1.3)
    ax.plot(tgl_t, akt_t, "-o", color="#333", ms=3, lw=1.3, label="Aktual")
    ax.plot(tgl_v, pred_v, "-o", color="#e0a63c", ms=3, lw=1.3, label=f"{k} validasi")
    ax.plot(tgl_t, pred_t, "-o", color="#c0392b", ms=3, lw=1.3, label=f"{k} uji")
    ax.axvline(pd.Timestamp(TEST_START), ls="--", color="gray", lw=0.8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylabel("Close BBCA (Rp)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(DIR_OUT / "prediksi_val_test.png", dpi=150)
    plt.close()
    for nama, a, p in [("Validasi", akt_v, pred_v), ("Uji", akt_t, pred_t)]:
        print(f"  {nama}: MAPE {np.mean(np.abs((a - p) / a)) * 100:.2f}%")


def bbca_vs_ihsg(df):
    """Memakai kolom ihsg yang sudah dimuat dari ihsg.csv oleh muat_dataset()."""
    m = df[["tanggal", "close", "ihsg"]].sort_values("tanggal").copy()
    m["ret_bbca"] = m["close"].pct_change()
    m["ret_ihsg"] = m["ihsg"].pct_change()
    m = m.dropna()
    r, p = stats.pearsonr(m["ret_bbca"], m["ret_ihsg"])
    beta, alpha, r_val, _, _ = stats.linregress(m["ret_ihsg"], m["ret_bbca"])
    print(f"\nBBCA vs IHSG: r={r:.3f} (p={p:.1e}), beta={beta:.3f}, R2={r_val ** 2:.3f}")

    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ax.scatter(m["ret_ihsg"] * 100, m["ret_bbca"] * 100, s=8, alpha=0.4)
    xx = np.linspace(m["ret_ihsg"].min(), m["ret_ihsg"].max(), 50)
    ax.plot(xx * 100, (alpha + beta * xx) * 100, color="#c0392b", label=f"r={r:.2f}, beta={beta:.2f}")
    ax.set_xlabel("Return IHSG (%)")
    ax.set_ylabel("Return BBCA (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(DIR_OUT / "bbca_vs_ihsg.png", dpi=150)
    plt.close()


def main():
    df = muat_dataset()
    hp = baca_hp()
    backtest(df, hp)
    simulasi_ke_depan(df, hp)
    plot_split(df)
    plot_val_test(df, hp)
    bbca_vs_ihsg(df)


if __name__ == "__main__":
    main()
