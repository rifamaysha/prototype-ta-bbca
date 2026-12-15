"""
Eksplorasi data untuk Bab III (Sub-bab Eksplorasi Data). Semua angka pada sub-bab itu berasal dari skrip ini.

Keluaran: outputs_final/eksplorasi_data/*.csv

Harga  : statistik deskriptif harga adjusted & volume, momen return, uji normalitas, arah harian,
         autokorelasi return dan |return| (Ljung-Box), volatilitas bergulir, return per hari dalam minggu.
Teks   : 514 artikel CNBC Indonesia berlabel manual: jumlah per tahun, kanal, panjang teks, token,
         bigram teratas, label manual per tahun, kata khas tiap label (log-odds).
Korpus : jam terbit artikel per media (dasar cut-off 16:00 WIB).
"""
import importlib
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

from config import DIR_OUT, MULAI_DATA, SUMBER

a08 = importlib.import_module("08_analisis_berita_harga")
OUT = DIR_OUT / "eksplorasi_data"
OUT.mkdir(parents=True, exist_ok=True)
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]
LABEL = ["Positive", "Neutral", "Negative"]

# stopword domain berita ekonomi, ditambahkan ke daftar Sastrawi
STOP_DOMAIN = {"jakarta", "cnbc", "indonesia", "wib", "persen", "rp", "baca", "juga", "tahun", "tbk", "pt",
               "kata", "ujar", "jelas", "sebut", "sementara", "hari", "pada", "dari", "yang", "dan", "ini",
               "itu", "dengan", "untuk", "dalam", "akan", "atau", "lebih", "secara", "sebesar", "hingga",
               "per", "the", "of", "and", "research", "market", "news", "detik", "com"}


def stopwords():
    try:
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
        sw = set(StopWordRemoverFactory().get_stop_words())
    except ImportError:
        print("Peringatan: Sastrawi tidak terpasang (pip install Sastrawi); hanya stopword domain yang dipakai.")
        sw = set()
    return sw | STOP_DOMAIN


def token(teks, sw):
    t = re.sub(r"[^a-z\s]", " ", str(teks).lower())
    return [w for w in t.split() if len(w) > 2 and w not in sw]


def simpan(df, nama, **kw):
    df.to_csv(OUT / nama, **kw)
    return df


def eda_harga():
    px = a08.muat_harga()
    px = px[px["tanggal"] >= pd.Timestamp(MULAI_DATA)].reset_index(drop=True)
    print(f"HARGA: {len(px)} hari bursa, {px['tanggal'].min().date()} s.d. {px['tanggal'].max().date()}, "
          f"nilai hilang {int(px[['open', 'high', 'low', 'close', 'volume']].isna().sum().sum())}")
    d = pd.DataFrame({"close": px["close"], "volume_juta": px["volume"] / 1e6}).describe().T
    print(simpan(d.round(2), "harga_deskriptif.csv").round(2).to_string())

    r = px["r"].dropna()
    jb, sh = stats.jarque_bera(r), stats.shapiro(r)
    mom = pd.Series({"n": len(r), "mean": r.mean(), "std": r.std(), "skewness": stats.skew(r),
                     "excess_kurtosis": stats.kurtosis(r), "min": r.min(), "max": r.max(),
                     "jarque_bera": jb.statistic, "p_jb": jb.pvalue, "shapiro_w": sh.statistic, "p_shapiro": sh.pvalue})
    print(simpan(mom.to_frame("nilai"), "return_momen.csv").to_string())

    arah = pd.cut(r, [-np.inf, -1e-12, 1e-12, np.inf], labels=["Down", "Flat", "Up"]).value_counts()
    arah = pd.DataFrame({"jumlah_hari": arah, "proporsi_%": arah / arah.sum() * 100}).loc[["Up", "Down", "Flat"]]
    print(simpan(arah.round(2), "arah_harian.csv").to_string())

    n = len(r)
    ac = pd.DataFrame({"lag": range(1, 31), "acf_return": acf(r, nlags=30)[1:],
                       "acf_abs_return": acf(r.abs(), nlags=30)[1:]})
    ac["batas_95"] = 1.96 / np.sqrt(n)
    simpan(ac.round(4), "acf_return.csv", index=False)
    lb = pd.DataFrame({"seri": ["return", "|return|"],
                       "Q_10": [acorr_ljungbox(r, [10])["lb_stat"].iat[0], acorr_ljungbox(r.abs(), [10])["lb_stat"].iat[0]],
                       "p_10": [acorr_ljungbox(r, [10])["lb_pvalue"].iat[0], acorr_ljungbox(r.abs(), [10])["lb_pvalue"].iat[0]],
                       "lag_di_luar_batas": [int((ac["acf_return"].abs() > ac["batas_95"]).sum()),
                                             int((ac["acf_abs_return"].abs() > ac["batas_95"]).sum())]})
    print(simpan(lb, "ljung_box.csv", index=False).round(4).to_string(index=False))

    vol = px["r"].rolling(20).std() * np.sqrt(252) * 100
    v = vol.dropna()
    simpan(pd.DataFrame({"median_%": [v.median()], "min_%": [v.min()], "maks_%": [v.max()],
                         "tanggal_maks": [px.loc[v.idxmax(), "tanggal"].date()]}).round(2), "volatilitas_bergulir.csv", index=False)
    print(f"Volatilitas 20 hari (disetahunkan): median {v.median():.1f}%, min {v.min():.1f}%, "
          f"maks {v.max():.1f}% ({px.loc[v.idxmax(), 'tanggal'].date()})")

    px["hari"] = px["tanggal"].dt.dayofweek
    g = px.dropna(subset=["r"]).groupby("hari")["r"]
    dow = pd.DataFrame({"hari": HARI, "mean_%": g.mean().values * 100, "std_%": g.std().values * 100, "n": g.size().values})
    dow["ik95_%"] = 1.96 * dow["std_%"] / np.sqrt(dow["n"])
    kw = stats.kruskal(*[x.values for _, x in g])
    simpan(dow.round(3), "return_per_hari.csv", index=False)
    print(dow.round(3).to_string(index=False), f"\nKruskal-Wallis antarhari p = {kw.pvalue:.3f}")
    pd.DataFrame([{"kruskal_H": kw.statistic, "p": kw.pvalue}]).to_csv(OUT / "return_per_hari_uji.csv", index=False)


def eda_teks():
    b = a08.muat_berita_mentah(a08.muat_harga()["tanggal"])
    c = b[b["sumber"] == "cnbc"].copy()
    c["tahun"] = c["waktu"].dt.year
    print(f"\nTEKS CNBC: {len(c)} artikel, URL ganda {int(c['url'].duplicated().sum())}, "
          f"judul kosong {int(c['judul'].isna().sum())}, isi kosong {int(c['body'].isna().sum())}")
    t = c["tahun"].value_counts().sort_index()
    print(simpan(pd.DataFrame({"artikel": t, "proporsi_%": (t / t.sum() * 100).round(2)}), "cnbc_per_tahun.csv").to_string())
    simpan(c.groupby(c["waktu"].dt.to_period("M")).size().rename("artikel").to_frame(), "cnbc_per_bulan.csv")

    kanal = c["url"].str.extract(r"cnbcindonesia\.com/([^/]+)/")[0].fillna("lainnya").value_counts()
    print(simpan(pd.DataFrame({"artikel": kanal, "proporsi_%": (kanal / kanal.sum() * 100).round(2)}), "cnbc_kanal.csv").to_string())

    c["kata_judul"] = c["judul"].astype(str).str.split().str.len()
    c["kata_isi"] = c["body"].astype(str).str.split().str.len()
    pj = c[["kata_judul", "kata_isi"]].describe().T
    print(simpan(pj.round(2), "cnbc_panjang_teks.csv").to_string())
    simpan(c[["kata_judul", "kata_isi"]], "cnbc_panjang_per_artikel.csv", index=False)

    sw = stopwords()
    tok_isi = c["body"].map(lambda x: token(x, sw))
    tok_judul = c["judul"].map(lambda x: token(x, sw))
    semua = [w for d in tok_isi for w in d]
    ringkas = pd.DataFrame([{"bagian": "isi", "token": len(semua), "kosakata_unik": len(set(semua))},
                            {"bagian": "judul", "token": sum(map(len, tok_judul)),
                             "kosakata_unik": len({w for d in tok_judul for w in d})}])
    print(simpan(ringkas, "cnbc_token.csv", index=False).to_string(index=False))
    bigram = Counter(f"{d[i]} {d[i + 1]}" for d in tok_isi for i in range(len(d) - 1))
    simpan(pd.DataFrame(bigram.most_common(20), columns=["bigram", "frekuensi"]), "cnbc_bigram_teratas.csv", index=False)
    print("Bigram teratas:", bigram.most_common(8))

    lab = pd.crosstab(c["tahun"], c["sentiment_manual"])[LABEL]
    lab["total"] = lab.sum(axis=1)
    lab.loc["total"] = lab.sum()
    print(simpan(lab, "label_manual_per_tahun.csv").to_string())

    # kata khas tiap label: log-odds rasio satu label vs dua label lain, smoothing +1, kata yang muncul di >= 25 artikel
    hitung = {k: Counter(w for d in tok_isi[c["sentiment_manual"] == k] for w in set(d)) for k in LABEL}
    total_dok = {k: int((c["sentiment_manual"] == k).sum()) for k in LABEL}
    df_kata = Counter(w for d in tok_isi for w in set(d))
    kosakata = [w for w, f in df_kata.items() if f >= 25]          # muncul di >= 25 artikel
    rows = []
    for k in LABEL:
        lain = [x for x in LABEL if x != k]
        nk, nl = total_dok[k], sum(total_dok[x] for x in lain)
        for w in kosakata:
            a, bb = hitung[k][w], sum(hitung[x][w] for x in lain)
            lo = np.log((a + 1) / (nk - a + 1)) - np.log((bb + 1) / (nl - bb + 1))
            rows.append({"label": k, "kata": w, "dok_label": a, "dok_lain": bb, "log_odds": lo})
    kk = pd.DataFrame(rows).sort_values(["label", "log_odds"], ascending=[True, False]).groupby("label").head(10)
    simpan(kk.round(3), "kata_khas_label_manual.csv", index=False)
    for k in LABEL:
        print(k, kk[kk["label"] == k]["kata"].tolist())

    p = b[b["relevan"] & ~b["kurs"]].copy()
    p["jam"] = p["waktu"].dt.hour
    jam = pd.crosstab(p["jam"], p["sumber"]).reindex(range(24), fill_value=0)[SUMBER]
    simpan(jam, "jam_terbit_per_media.csv")
    jd = pd.crosstab(p["jendela"], p["sumber"], normalize="columns")[SUMBER] * 100
    print("\nJendela terbit per media (%):"); print(simpan(jd.round(1), "jendela_terbit_per_media.csv").to_string())
    bulan = pd.crosstab(p["tau"].dt.to_period("M"), p["sumber"])[SUMBER]
    simpan(bulan, "artikel_per_bulan_media.csv")


if __name__ == "__main__":
    eda_harga()
    eda_teks()
    print("\nTersimpan di:", OUT)
