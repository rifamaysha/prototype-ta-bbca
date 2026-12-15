"""
Analisis tambahan:
1. Korelasi sentimen vs return ke depan dengan galat baku Newey-West (HAC).
   Uji Pearson biasa terlalu optimis karena sentimen di-forward-fill dan return
   t -> t+h saling tumpang tindih.
2. Validasi prediksi IndoBERT terhadap label manual sampel Bisnis.com/Kontan.
"""
import math

import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score)

from config import (ALPHA, DIR_OUT, FILE_BERITA_SENTIMEN, FILE_DATASET, FILE_LABEL_VALIDASI,
                    SERI, TRAIN_END)

LABELS = ["Negative", "Neutral", "Positive"]
POLA_KURS = r"\bkurs\b"


def uji_newey_west():
    df = pd.read_csv(FILE_DATASET, parse_dates=["tanggal"]).sort_values("tanggal").reset_index(drop=True)
    latih = df["tanggal"] <= pd.Timestamp(TRAIN_END)
    lag_dasar = math.ceil(4 * (latih.sum() / 100) ** (2 / 9))

    rows = []
    for s in SERI:
        for h in [0, 1, 5, 10, 22]:
            if h == 0:
                ret = df["close"] / df["close"].shift(1) - 1
            else:
                ret = df["close"].shift(-h) / df["close"] - 1
            sub = pd.DataFrame({"S": df[f"sent_{s}_ffill_roll3"], "R": ret})[latih].dropna()
            r, p_biasa = stats.pearsonr(sub["S"], sub["R"])
            z = (sub["S"] - sub["S"].mean()) / sub["S"].std()
            lag = max(lag_dasar, h)
            fit = sm.OLS(sub["R"].values, sm.add_constant(z.values)).fit(cov_type="HAC",
                                                                          cov_kwds={"maxlags": lag})
            rows.append({"sumber": s, "horizon": h, "n": len(sub), "pearson_r": r,
                         "p_pearson_biasa": p_biasa, "beta_pct_per_1sd": fit.params[1] * 100,
                         "t_newey_west": fit.tvalues[1], "p_newey_west": fit.pvalues[1], "nw_lag": lag,
                         "signifikan_biasa": p_biasa < ALPHA, "signifikan_newey_west": fit.pvalues[1] < ALPHA})
    res = pd.DataFrame(rows)
    res.round(5).to_csv(DIR_OUT / "uji_newey_west_horizon.csv", index=False)

    print(f"Korelasi sentimen vs return (data latih, lag Newey-West = max({lag_dasar}, h))")
    print(res[["sumber", "horizon", "pearson_r", "p_pearson_biasa", "p_newey_west"]]
          .round(4).to_string(index=False))
    sig = res[res.signifikan_newey_west]
    print("Signifikan setelah koreksi:",
          ", ".join(f"{a} h={b}" for a, b in zip(sig.sumber, sig.horizon)) or "tidak ada")


def evaluasi_label(isi, populasi):
    rows = []
    for nama in ["bisnis", "kontan", "bisnis+kontan"]:
        sub = isi if nama == "bisnis+kontan" else isi[isi.sumber == nama]
        pop = populasi if nama == "bisnis+kontan" else populasi[populasi.sumber == nama]
        if len(sub) < 5:
            continue
        y, p = sub["label_manual"], sub["sentiment_pred"]
        # sampel diambil berstrata per label prediksi, jadi akurasi dibobot ke proporsi populasi
        bobot = pop["sentiment_pred"].value_counts(normalize=True)
        akurasi_kelas = (y == p).groupby(sub["sentiment_pred"]).mean()
        w = bobot.reindex(akurasi_kelas.index).fillna(0)
        rows.append({"sumber": nama, "n": len(sub), "akurasi_sampel": accuracy_score(y, p),
                     "akurasi_terbobot_populasi": float((akurasi_kelas * w).sum() / w.sum()),
                     "f1_macro": f1_score(y, p, average="macro", labels=LABELS, zero_division=0),
                     "cohen_kappa": cohen_kappa_score(y, p, labels=LABELS)})
    return pd.DataFrame(rows)


def validasi_label():
    if not FILE_LABEL_VALIDASI.exists():
        print("File label validasi belum ada, bagian ini dilewati.")
        return
    lab = pd.read_excel(FILE_LABEL_VALIDASI, sheet_name="label")
    lab["label_manual"] = lab["label_manual"].astype(str).str.strip().str.capitalize()
    lab = lab[lab["label_manual"].isin(LABELS)]

    pred = pd.read_excel(FILE_BERITA_SENTIMEN, sheet_name="scraped_data")
    pred["idx_asli"] = pred.index
    lab = lab.merge(pred[["idx_asli", "sentiment_pred"]], on="idx_asli", how="left")
    populasi = pred[(pred["sumber"] != "cnbc") & (pred["relevan_bbca"].astype(str).str.upper() == "TRUE")]

    lab["kurs"] = lab["judul"].astype(str).str.contains(POLA_KURS, case=False, regex=True)
    kurs_pop = populasi["judul"].astype(str).str.contains(POLA_KURS, case=False, regex=True)

    hasil = []
    for cakupan, isi, pop in [("semua", lab, populasi), ("tanpa_kurs", lab[~lab.kurs], populasi[~kurs_pop])]:
        tab = evaluasi_label(isi, pop)
        tab.insert(0, "cakupan", cakupan)
        hasil.append(tab)
        print(f"\nValidasi IndoBERT ({cakupan}, n={len(isi)})")
        print(tab.drop(columns="cakupan").round(3).to_string(index=False))

    data_dipakai = lab[~lab.kurs]
    cm = pd.DataFrame(confusion_matrix(data_dipakai["label_manual"], data_dipakai["sentiment_pred"], labels=LABELS),
                      index=[f"manual_{l}" for l in LABELS], columns=[f"pred_{l}" for l in LABELS])
    print("\nConfusion matrix (tanpa kurs):")
    print(cm.to_string())
    print(classification_report(data_dipakai["label_manual"], data_dipakai["sentiment_pred"],
                                labels=LABELS, zero_division=0, digits=3))

    pd.concat(hasil, ignore_index=True).round(4).to_csv(DIR_OUT / "validasi_indobert_bisnis_kontan.csv", index=False)
    cm.to_csv(DIR_OUT / "validasi_confusion_matrix.csv")


if __name__ == "__main__":
    uji_newey_west()
    validasi_label()
