"""
Analisis lag sentimen terhadap return BBCA untuk tiap sumber berita.

Korelasi Pearson dan Spearman pada lag 0-3, hanya memakai data latih (s.d. TRAIN_END).
Bobot lag 1-3:
  - >= 2 lag signifikan : bobot sebanding |r|
  - 1 lag signifikan    : bobot 1 pada lag tersebut
  - tidak ada           : bobot rata (1/3)
Catatan TA: bobot lag TIDAK dipakai sebagai fitur model (S2/S3/S7/S8 dihapus). Hasil script ini
hanya untuk Bab 4 (dasar pembatasan lag). Analisis utama Bab 4 ada di 08_analisis_berita_harga.py.
"""
import json
from math import sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import (ALPHA, DIR_OUT, FILE_DATASET_CNBC, FILE_SENTIMEN_HARIAN,
                    LAGS, SERI, TRAIN_END)


def korelasi_lag(df, kolom, lags, mask):
    rows = []
    for lag in lags:
        sub = pd.DataFrame({"S": df[kolom].shift(lag), "R": df["return"]})[mask.values].dropna()
        pr, pp = stats.pearsonr(sub["S"], sub["R"])
        sr, sp = stats.spearmanr(sub["S"], sub["R"])
        rows.append({"lag": lag, "pearson_r": pr, "pearson_p": pp, "spearman_r": sr,
                     "spearman_p": sp, "n": len(sub), "significant": pp < ALPHA, "abs_r": abs(pr)})
    return pd.DataFrame(rows)


def hitung_bobot(res):
    sig = res["significant"].values
    abs_r = res["abs_r"].values
    w = np.zeros(len(res))
    if sig.sum() >= 2:
        w = abs_r * sig / (abs_r * sig).sum()
        strategi = "multi_lag_weighted"
    elif sig.sum() == 1:
        w[sig] = 1.0
        strategi = "single_lag"
    else:
        w = np.ones(len(res)) / len(res)
        strategi = "fallback_uniform"
    return w, strategi


def muat_data():
    base = pd.read_csv(FILE_DATASET_CNBC)
    base.columns = base.columns.str.strip()
    base["tanggal"] = pd.to_datetime(base["tanggal"])
    base = base.drop_duplicates("tanggal").sort_values("tanggal").reset_index(drop=True)

    ms = pd.read_csv(FILE_SENTIMEN_HARIAN).rename(columns={"Date": "tanggal"})
    ms["tanggal"] = pd.to_datetime(ms["tanggal"])
    kolom_ms = [c for c in ms.columns if c.startswith(("sent_", "n_"))]

    df = base.merge(ms[["tanggal"] + kolom_ms], on="tanggal", how="left")
    for s in SERI:
        df[f"sent_{s}_ffill_roll3"] = df[f"sent_{s}_ffill_roll3"].ffill().fillna(0.0)
        df[f"n_{s}"] = df[f"n_{s}"].fillna(0).astype(int)
    if "return" not in df.columns:
        df["return"] = df["close"].pct_change()
    return base, df


def tabel_cakupan(df, latih):
    rows = []
    for nama, m in [("semua", np.ones(len(df), bool)), ("latih", latih.values), ("uji", ~latih.values)]:
        row = {"periode": nama, "hari_bursa": int(m.sum())}
        for s in SERI:
            row[f"{s}_hari_berberita_%"] = round(100 * (df.loc[m, f"n_{s}"] > 0).mean(), 1)
            row[f"{s}_artikel"] = int(df.loc[m, f"n_{s}"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def plot_lag(lag_res, ringkasan):
    fig, axes = plt.subplots(1, len(SERI), figsize=(4 * len(SERI), 4), sharey=True)
    for ax, s in zip(axes, SERI):
        r = lag_res[lag_res.sumber == s]
        warna = ["#3498db" if l == 0 else ("#e74c3c" if g else "#95a5a6")
                 for l, g in zip(r["lag"], r["significant"])]
        ax.bar([f"L{int(l)}" for l in r["lag"]], r["pearson_r"], color=warna, edgecolor="black")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{s} ({ringkasan[s]['strategy']})", fontsize=10)
        ax.grid(alpha=0.3, axis="y")
        for i, x in enumerate(r.itertuples()):
            ax.annotate(f"p={x.pearson_p:.2f}", (i, x.pearson_r), xytext=(0, 4 if x.pearson_r >= 0 else -12),
                        textcoords="offset points", ha="center", fontsize=7)
    axes[0].set_ylabel("Pearson r (data latih)")
    plt.suptitle("Korelasi sentimen vs return BBCA per sumber (merah = signifikan)")
    plt.tight_layout()
    plt.savefig(DIR_OUT / "lag_correlation_multisumber.png", dpi=150)
    plt.close()


def main():
    base, df = muat_data()
    latih = df["tanggal"] <= pd.Timestamp(TRAIN_END)
    print(f"{len(df)} hari bursa ({df.tanggal.min().date()} - {df.tanggal.max().date()})")

    if "sentiment_mean_ffill_roll3" in df.columns:
        r = df[["sentiment_mean_ffill_roll3", "sent_cnbc_ffill_roll3"]].corr().iloc[0, 1]
        print(f"Cek konsistensi CNBC lama vs baru: r = {r:.3f}")

    cakupan = tabel_cakupan(df, latih)
    cakupan.to_csv(DIR_OUT / "cakupan_berita_per_sumber.csv", index=False)
    print("\n" + cakupan.T.to_string(header=False))

    semua, ringkasan = [], {}
    for s in SERI:
        kolom = f"sent_{s}_ffill_roll3"
        res_all = korelasi_lag(df, kolom, [0] + LAGS, latih)
        res_all.insert(0, "sumber", s)
        semua.append(res_all)

        res = res_all[res_all["lag"].isin(LAGS)].reset_index(drop=True)
        w, strategi = hitung_bobot(res)
        for l in LAGS:
            df[f"S_lag{l}_{s}"] = df[kolom].shift(l)
        df[f"S_weighted_{s}"] = sum(w[i] * df[f"S_lag{l}_{s}"] for i, l in enumerate(LAGS))
        df[f"S_simple_avg_{s}"] = df[[f"S_lag{l}_{s}" for l in LAGS]].mean(axis=1)
        ringkasan[s] = {"kolom": kolom, "strategy": strategi,
                        "n_significant_lag1_3": int(res["significant"].sum()),
                        "weights": {f"lag{l}": round(float(w[i]), 4) for i, l in enumerate(LAGS)}}

        print(f"\n{s.upper()}")
        print(res_all[["lag", "pearson_r", "pearson_p", "spearman_r", "spearman_p", "n"]]
              .round(4).to_string(index=False))
        print(f"strategi: {strategi}, bobot: {[round(float(v), 3) for v in w]}")

    lag_res = pd.concat(semua, ignore_index=True)
    lag_res.to_csv(DIR_OUT / "lag_analysis_results_multisumber.csv", index=False)

    # robustness: skor harian mentah (tanpa ffill/rolling)
    rob = []
    for s in SERI:
        for l in LAGS:
            sub = pd.DataFrame({"S": df[f"sent_{s}"].shift(l), "R": df["return"]})[latih.values].dropna()
            if len(sub) >= 10:
                r, p = stats.pearsonr(sub["S"], sub["R"])
                rob.append({"sumber": s, "lag": l, "r": r, "p": p, "n": len(sub)})
    rob = pd.DataFrame(rob)
    rob.to_csv(DIR_OUT / "lag_robustness_raw_multisumber.csv", index=False)
    print("\nRobustness (skor mentah):")
    print(rob.pivot(index="sumber", columns="lag", values="p").round(3).to_string())

    # sentimen hari t vs return kumulatif t -> t+h
    fh = []
    for s in SERI:
        for h in [1, 5, 10, 22]:
            fwd = df["close"].shift(-h) / df["close"] - 1
            sub = pd.DataFrame({"S": df[f"sent_{s}_ffill_roll3"], "R": fwd})[latih.values].dropna()
            r, p = stats.pearsonr(sub["S"], sub["R"])
            fh.append({"sumber": s, "horizon": h, "r": r, "p": p, "n": len(sub)})
    pd.DataFrame(fh).to_csv(DIR_OUT / "forward_horizon_correlation_multisumber.csv", index=False)
    print(f"\n|r| minimum signifikan (n={int(latih.sum())}): {1.96 / sqrt(latih.sum()):.3f}")

    plot_lag(lag_res, ringkasan)

    kolom_baru = [c for s in SERI for c in (
        f"sent_{s}_ffill_roll3", f"n_{s}", f"S_lag1_{s}", f"S_lag2_{s}", f"S_lag3_{s}",
        f"S_weighted_{s}", f"S_simple_avg_{s}")]
    keep = list(base.columns) + [c for c in kolom_baru if c not in base.columns]
    df[keep].to_csv(DIR_OUT / "dataset_lag_multisumber.csv", index=False)  # arsip analisis lag; dataset model dibuat di lstm_utils
    json.dump({"train_end": TRAIN_END, "alpha": ALPHA, "sources": ringkasan},
              open(DIR_OUT / "lag_analysis_summary_multisumber.json", "w"), indent=2)
    print("\nTersimpan:", DIR_OUT / "dataset_lag_multisumber.csv")


if __name__ == "__main__":
    main()
