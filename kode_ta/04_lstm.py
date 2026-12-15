"""
Pelatihan dan evaluasi LSTM untuk skenario S1, S4, S5, S6 (horizon t+5).

Desain faktorial 2x2:
                      tanpa IHSG   dengan IHSG
  tanpa sentimen        S1           S5
  dengan sentimen       S4           S6
Sentimen = berita gabungan CNBC + Bisnis.com + Kontan (S_decay half-life 3 + has_news).
Random walk (harga t+5 = harga t) dihitung sebagai garis acuan.

1. Hyperparameter tetap = konfigurasi jurnal (tanpa tuning ulang, jadi tidak ada kebocoran
   dari periode uji fold mana pun).
2. Walk-forward validation 6 fold x 3 seed; prediksi tiap fold = rata-rata 3 seed (disimpan).
3. Error per horizon t+1..t+5 dan sensitivitas lookback (data uji).
4. Testing final Jul-Des 2025, ensemble 3 seed.
5. Harga aktual vs prediksi, akumulasi error, error hari berita vs tanpa berita,
   permutation feature importance.
"""
import json
from math import sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow.keras.backend as K
from sklearn.metrics import mean_squared_error

from config import DIR_OUT, HORIZON, TRAIN_END
from lstm_utils import (FILE_HP, FINAL_SEEDS, WFV_SEEDS, FITUR_IHSG, FITUR_SENTIMEN, FOLDS, SKENARIO, WFV_SEED,
                        filter_periode, hp_default, metrik, metrik_naif, muat_dataset,
                        prediksi_return, run_split)

METRIK = ["MAE", "RMSE", "MAPE", "TAE", "Bias", "MAE_return_pct", "R2", "DirAcc"]
WARNA = {"S1": "#3498db", "S4": "#2ecc71", "S5": "#e67e22", "S6": "#9b59b6", "RW": "gray"}


def tanggal_asal(df, tgl_target, h=HORIZON):
    """Hari asal prediksi t untuk setiap tanggal target t+h."""
    posisi = {d: i for i, d in enumerate(df["tanggal"])}
    return np.array([df["tanggal"].iloc[posisi[pd.Timestamp(d)] - h] for d in tgl_target])


def walk_forward(df, hp):
    print(f"\nWalk-forward validation ({len(FOLDS)} fold x {len(WFV_SEEDS)} seed, prediksi di-ensemble)")
    rows, naif, pred_rows, seed_rows = [], [], [], []
    for k, (nama, fitur) in SKENARIO.items():
        for i, (train_end, a, b) in enumerate(FOLDS, 1):
            prediksi = []
            for seed in WFV_SEEDS:
                out = run_split(df, fitur, train_end, filter_periode(a, b), seed, hp)
                if out is None:
                    break
                tgl, akt, pred, awal = out
                prediksi.append(pred)
                seed_rows.append({"skenario": k, "fold": i, "seed": seed, **metrik(akt, pred, awal)})
            if not prediksi:
                continue
            pred_ens = np.mean(prediksi, axis=0)
            mae_seed = [r["MAE"] for r in seed_rows if r["skenario"] == k and r["fold"] == i]
            rows.append({"skenario": k, "fold": i, **metrik(akt, pred_ens, awal),
                         "MAE_sd_seed": float(np.std(mae_seed))})
            pred_rows.append(pd.DataFrame({"skenario": k, "fold": i, "tanggal_target": tgl,
                                           "tanggal_asal": tanggal_asal(df, tgl), "harga_awal": awal,
                                           "aktual": akt, "prediksi": pred_ens}))
            print(f"  {k} fold {i}: MAE ensemble={rows[-1]['MAE']:.1f}  "
                  f"per seed={', '.join(f'{m:.1f}' for m in mae_seed)}")
    pd.DataFrame(seed_rows).to_csv(DIR_OUT / "wfv_results_per_seed.csv", index=False)
    for i, (_, a, b) in enumerate(FOLDS, 1):
        m = metrik_naif(df, filter_periode(a, b))
        if m:
            naif.append({"skenario": "RW", "fold": i, **m})
    wfv = pd.concat([pd.DataFrame(rows), pd.DataFrame(naif)], ignore_index=True)
    wfv.to_csv(DIR_OUT / "wfv_results.csv", index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(DIR_OUT / "wfv_predictions.csv", index=False)

    # Konsistensi: rata-rata, simpangan antar fold, peringkat, dan jumlah fold yang mengalahkan RW
    mae = wfv.pivot(index="fold", columns="skenario", values="MAE")
    peringkat = mae.drop(columns="RW").rank(axis=1)
    ringkas = []
    for k in list(SKENARIO) + ["RW"]:
        s = wfv[wfv["skenario"] == k]
        row = {"skenario": k, "nama": SKENARIO[k][0] if k in SKENARIO else "Random walk"}
        for m in METRIK:
            row[f"{m}_mean"] = s[m].mean()
            row[f"{m}_std"] = s[m].std()
        row["CV_MAE"] = s["MAE"].std() / s["MAE"].mean()
        if k in SKENARIO:
            row["MAE_sd_seed_rata2"] = s["MAE_sd_seed"].mean()
        if k in SKENARIO:
            row["peringkat_MAE_rata2"] = peringkat[k].mean()
            row["fold_kalahkan_RW"] = int((mae[k] < mae["RW"]).sum())
        ringkas.append(row)
    ringkas = pd.DataFrame(ringkas)
    ringkas.to_csv(DIR_OUT / "wfv_summary.csv", index=False)
    print("\nRingkasan WFV (rata-rata 6 fold)")
    for r in ringkas.itertuples():
        print(f"  {r.skenario:<3} MAE={r.MAE_mean:7.1f}  RMSE={r.RMSE_mean:7.1f}  MAPE={r.MAPE_mean:.2f}%  "
              f"CV_MAE={r.CV_MAE:.2f}")


def multi_horizon(df, hp, pilih_uji):
    print("\nError per horizon (data uji)")
    rows = []
    for h in [1, 2, 3, 4, 5]:
        rw = metrik_naif(df, pilih_uji, h=h)
        row = {"horizon": h, "RW_MAE": rw["MAE"], "RW_MAPE": rw["MAPE"]}
        for k, (_, fitur) in SKENARIO.items():
            m = metrik(*run_split(df, fitur, TRAIN_END, pilih_uji, 42, hp, h=h)[1:])
            row[f"{k}_MAE"], row[f"{k}_MAPE"] = m["MAE"], m["MAPE"]
        rows.append(row)
        print("  t+%d: " % h + "  ".join(f"{k} {row[f'{k}_MAE']:.1f}" for k in list(SKENARIO) + ["RW"]))
    mh = pd.DataFrame(rows)
    mh.to_csv(DIR_OUT / "multi_horizon.csv", index=False)

    plt.figure(figsize=(9, 4.5))
    for k in list(SKENARIO) + ["RW"]:
        plt.plot(mh["horizon"], mh[f"{k}_MAE"], "o-" if k != "RW" else "^--", color=WARNA[k], label=k)
    plt.xlabel("Horizon (hari bursa)")
    plt.ylabel("MAE (Rp)")
    plt.title("MAE per horizon, uji Jul-Des 2025")
    plt.xticks(mh["horizon"])
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(DIR_OUT / "multi_horizon.png", dpi=150)
    plt.close()


def sensitivitas_lookback(df, hp, pilih_uji):
    rows = []
    for L in [30, 60, 90]:
        m = metrik(*run_split(df, SKENARIO["S1"][1], TRAIN_END, pilih_uji, 42, hp, L=L)[1:])
        rows.append({"lookback": L, "MAE": m["MAE"], "RMSE": m["RMSE"], "MAPE": m["MAPE"]})
        print(f"  lookback {L}: MAE={m['MAE']:.1f}  MAPE={m['MAPE']:.2f}%")
    pd.DataFrame(rows).to_csv(DIR_OUT / "lookback_sensitivity.csv", index=False)


def test_final(df, hp, pilih_uji):
    print(f"\nTesting final Jul-Des 2025 (ensemble {len(FINAL_SEEDS)} seed)")
    rows, ens = [], {}
    for k, (nama, fitur) in SKENARIO.items():
        per_seed, prediksi = [], []
        for seed in FINAL_SEEDS:
            tgl, akt, pred, awal = run_split(df, fitur, TRAIN_END, pilih_uji, seed, hp)
            per_seed.append(metrik(akt, pred, awal))
            prediksi.append(pred)
        pred_ens = np.mean(prediksi, axis=0)
        m_ens = metrik(akt, pred_ens, awal)
        ens[k] = (tgl, akt, pred_ens, awal)
        for m in METRIK:
            rows.append({"skenario": k, "metric": m, "mean_seed": np.mean([x[m] for x in per_seed]),
                         "std_seed": np.std([x[m] for x in per_seed]), "ensemble": m_ens[m]})
        print(f"  {k:<3} {nama:<24} MAE={m_ens['MAE']:.1f}  RMSE={m_ens['RMSE']:.1f}  "
              f"MAPE={m_ens['MAPE']:.2f}%  TAE={m_ens['TAE']:,.0f}")
    naif = metrik_naif(df, pilih_uji)
    for m in METRIK:
        rows.append({"skenario": "RW", "metric": m, "mean_seed": naif[m], "std_seed": 0.0, "ensemble": naif[m]})
    print(f"  RW  {'Random walk':<24} MAE={naif['MAE']:.1f}  RMSE={naif['RMSE']:.1f}  "
          f"MAPE={naif['MAPE']:.2f}%  TAE={naif['TAE']:,.0f}")
    pd.DataFrame(rows).to_csv(DIR_OUT / "final_test_results.csv", index=False)

    tgl, akt, _, awal = ens["S1"]
    pred = {"tanggal": pd.to_datetime(tgl).astype(str),
            "tanggal_asal": pd.to_datetime(tanggal_asal(df, tgl)).astype(str),
            "harga_awal": awal, "y_true": akt}
    pred.update({f"pred_{k}": ens[k][2] for k in SKENARIO})
    pred["pred_RW"] = awal
    pd.DataFrame(pred).to_csv(DIR_OUT / "final_predictions.csv", index=False)
    return ens


def aktual_vs_prediksi(ens):
    tgl, akt, _, awal = ens["S1"]
    tabel = pd.DataFrame({"tanggal": pd.to_datetime(tgl), "harga_aktual": akt})
    for k in list(SKENARIO) + ["RW"]:
        p = awal if k == "RW" else ens[k][2]
        tabel[f"prediksi_{k}"] = p
        tabel[f"selisih_{k}"] = akt - p                      # e = aktual - prediksi (Rp)
        tabel[f"error_{k}_%"] = (akt - p) / akt * 100
    tabel.to_csv(DIR_OUT / "real_vs_prediksi.csv", index=False)
    for k in list(SKENARIO) + ["RW"]:
        e = tabel[f"selisih_{k}"].abs()
        print(f"  {k}: rata-rata |selisih| Rp{e.mean():,.0f}, total Rp{e.sum():,.0f}, "
              f"dalam +-2%: {np.mean(tabel[f'error_{k}_%'].abs() <= 2) * 100:.1f}% hari")

    fig, ax = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(tabel["tanggal"], akt, color="black", lw=2, label="Aktual")
    for k in SKENARIO:
        ax[0].plot(tabel["tanggal"], tabel[f"prediksi_{k}"], color=WARNA[k], alpha=0.85, label=k)
    ax[0].plot(tabel["tanggal"], tabel["prediksi_RW"], color="gray", ls="--", alpha=0.7, label="RW")
    ax[0].set_ylabel("Close adjusted (Rp)")
    ax[0].set_title(f"Aktual vs prediksi (t+{HORIZON}), uji Jul-Des 2025")
    ax[0].legend(ncol=6)
    for k in list(SKENARIO) + ["RW"]:
        ax[1].plot(tabel["tanggal"], tabel[f"selisih_{k}"].abs().cumsum(), color=WARNA[k],
                   ls="--" if k == "RW" else "-", label=k)
    ax[1].set_ylabel("Akumulasi |error| (Rp)")
    ax[1].set_title("Akumulasi absolute error")
    ax[1].legend(ncol=5)
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(DIR_OUT / "real_vs_prediksi.png", dpi=150)
    plt.close()


def error_hari_berita(df):
    """MAE per kelompok: ada / tidak ada berita pada hari asal prediksi t (prediksi WFV gabungan)."""
    wfv = pd.read_csv(DIR_OUT / "wfv_predictions.csv", parse_dates=["tanggal_target", "tanggal_asal"])
    berita = df.set_index("tanggal")["has_news"]
    wfv["ada_berita"] = wfv["tanggal_asal"].map(berita).fillna(0).astype(int)
    wfv["abs_error"] = (wfv["aktual"] - wfv["prediksi"]).abs()
    wfv["abs_error_RW"] = (wfv["aktual"] - wfv["harga_awal"]).abs()
    rows = []
    for (k, b), g in wfv.groupby(["skenario", "ada_berita"]):
        rows.append({"skenario": k, "kelompok": "ada berita" if b else "tanpa berita", "n": len(g),
                     "MAE": g["abs_error"].mean(), "MAE_RW": g["abs_error_RW"].mean(),
                     "rMAE": g["abs_error"].mean() / g["abs_error_RW"].mean()})
    tabel = pd.DataFrame(rows)
    tabel.to_csv(DIR_OUT / "error_hari_berita.csv", index=False)
    print("\nMAE WFV per kelompok hari asal (ada/tanpa berita)")
    print(tabel.round(3).to_string(index=False))


def feature_importance(df, hp, pilih_uji, skenario=("S4", "S6")):
    print("\nPermutation feature importance")
    fig, axes = plt.subplots(1, len(skenario), figsize=(6 * len(skenario), 6))
    for ax, k in zip(np.atleast_1d(axes), skenario):
        fitur = SKENARIO[k][1]
        model, scaler_y, X, akt, awal = run_split(df, fitur, TRAIN_END, pilih_uji, 42, hp,
                                                  kembalikan_model=True)

        def rmse(Xin):
            return sqrt(mean_squared_error(akt, awal * (1 + prediksi_return(model, scaler_y, Xin))))

        base = rmse(X)
        rng = np.random.default_rng(42)
        imp = []
        for j, nama in enumerate(fitur):
            naik = []
            for _ in range(3):
                Xp = X.copy()
                Xp[:, :, j] = X[rng.permutation(len(X)), :, j]
                naik.append(rmse(Xp) - base)
            imp.append({"fitur": nama, "kenaikan_RMSE": np.mean(naik)})
        K.clear_session()

        imp = pd.DataFrame(imp).sort_values("kenaikan_RMSE", ascending=False).reset_index(drop=True)
        imp.to_csv(DIR_OUT / f"feature_importance_{k}.csv", index=False)
        for nama in [f for f in fitur if f in FITUR_SENTIMEN + FITUR_IHSG]:
            print(f"  {k} {nama}: peringkat {imp.index[imp['fitur'] == nama][0] + 1}/{len(fitur)}")
        warna = ["#e67e22" if f in FITUR_SENTIMEN else "#9b59b6" if f in FITUR_IHSG else "#3498db"
                 for f in imp["fitur"][::-1]]
        ax.barh(imp["fitur"][::-1], imp["kenaikan_RMSE"][::-1], color=warna)
        ax.set_xlabel("Kenaikan RMSE (oranye = sentimen, ungu = IHSG)")
        ax.set_title(k)
    plt.tight_layout()
    plt.savefig(DIR_OUT / "feature_importance.png", dpi=150)
    plt.close()


def main():
    df = muat_dataset()
    print(f"Data: {len(df)} baris ({df.tanggal.min().date()} - {df.tanggal.max().date()}), "
          f"hari berberita {df.has_news.mean():.1%}")
    pilih_uji = filter_periode(TRAIN_END)

    hp = hp_default()                      # konfigurasi jurnal: LSTM 128-64, dropout 0.2, Adam 1e-3, batch 32
    json.dump(hp, open(FILE_HP, "w"), indent=2)
    print("Hyperparameter:", hp)

    walk_forward(df, hp)
    error_hari_berita(df)
    multi_horizon(df, hp, pilih_uji)
    sensitivitas_lookback(df, hp, pilih_uji)
    ens = test_final(df, hp, pilih_uji)
    aktual_vs_prediksi(ens)
    feature_importance(df, hp, pilih_uji)


if __name__ == "__main__":
    main()
