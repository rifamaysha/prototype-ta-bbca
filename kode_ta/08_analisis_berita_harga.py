"""
Analisis hubungan berita dan harga BBCA untuk Bab 4 (RQ1 dan RQ2). Tidak memakai model LSTM.

Profil korpus (Bab III): jumlah artikel, cakupan hari, duplikasi, label per media.
RQ1  Korelasi sentimen vs return pada lag -2..3 (lag negatif = return SEBELUM berita, uji arah terbalik)
     dan korelasi per jendela jam terbit (apakah berita mendahului atau melaporkan harga).
RQ2  Pergerakan harga pada hari dengan vs tanpa berita dalam dataset, per kelas sentimen dominan,
     regresi |return| dengan kontrol volatilitas (Newey-West), dan studi peristiwa.

Definisi:
- Hari informasi tau = hari bursa pertama yang penutupannya terjadi setelah berita terbit
  (cut-off 16:00 WIB; akhir pekan/libur -> hari bursa berikutnya).
- S_tau = rata-rata sentiment_score (P(pos) - P(neg)) semua artikel dengan hari informasi tau.
- Lag k = korelasi S_tau dengan return hari bursa tau+k. Sampel = hari berberita saja.
- Semua uji memakai data latih (<= TRAIN_END), kecuali disebut lain.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from config import (AKHIR_JAM_PANDEMI, DIR_OUT, FILE_BERITA_SENTIMEN, FILE_DATASET_CNBC, FILE_OHLCV, JAM_CUTOFF,
                    JAM_CUTOFF_PANDEMI, MULAI_DATA, SUMBER, TRAIN_END)

OUT = DIR_OUT / "analisis_berita_harga"
OUT.mkdir(exist_ok=True)
POLA_LAPORAN_PASAR = (r"IHSG|LQ45|IDX30|indeks|ditutup|dibuka|sesi [12I]|net (?:buy|sell)|"
                      r"asing (?:borong|lepas|jual|beli|obral|buru)|top (?:gainers|losers)|"
                      r"saham.{0,40}(?:naik|turun|menguat|melemah|anjlok|melonjak|merah|hijau|ambles|terkoreksi)|"
                      r"(?:naik|turun|menguat|melemah|anjlok|melonjak|ambles|terkoreksi).{0,15}(?:saham|harga)")


def muat_harga():
    px = pd.read_excel(FILE_OHLCV)
    px["tanggal"] = pd.to_datetime(px["tanggal"]).dt.normalize()
    px = px.sort_values("tanggal").reset_index(drop=True)
    px["r"] = px["close"].pct_change()
    px["gap"] = px["open"] / px["close"].shift() - 1          # pergerakan sebelum sesi dibuka
    px["intraday"] = px["close"] / px["open"] - 1
    px["abs_r"] = px["r"].abs()
    px["rentang"] = (px["high"] - px["low"]) / px["close"].shift()
    logv = np.log(px["volume"].replace(0, np.nan))
    px["vol_abnormal"] = logv - logv.rolling(20).mean().shift()
    px["abs_r_prev"] = px["abs_r"].shift()
    px["vol20_prev"] = px["r"].rolling(20).std().shift()
    return px


def muat_berita_mentah(hari_bursa, batas_per_era=False):
    """Seluruh artikel hasil scraping + hari informasi tau + penanda (tanpa penyaringan).

    batas_per_era=True: batas 15.00 WIB sebelum AKHIR_JAM_PANDEMI (jam bursa pandemi), 16.00 sesudahnya.
    """
    b = pd.read_excel(FILE_BERITA_SENTIMEN, sheet_name="scraped_data")
    b["relevan"] = b["relevan_bbca"].astype(str).str.upper().isin(["TRUE", "1"])
    b["kurs"] = b["judul"].astype(str).str.contains(r"\bkurs\b", case=False, regex=True)
    b["waktu"] = pd.to_datetime(b["waktu_publikasi"], errors="coerce")
    jam = b["waktu"].dt.hour + b["waktu"].dt.minute / 60
    batas = int(JAM_CUTOFF[:2]) + int(JAM_CUTOFF[3:]) / 60
    if batas_per_era:
        lama = int(JAM_CUTOFF_PANDEMI[:2]) + int(JAM_CUTOFF_PANDEMI[3:]) / 60
        batas = pd.Series(np.where(b["waktu"] < pd.Timestamp(AKHIR_JAM_PANDEMI), lama, batas), index=b.index)
    acuan = (b["waktu"].dt.normalize() + pd.to_timedelta((jam >= batas).astype(int), unit="D"))
    hb = hari_bursa.values
    pos = np.searchsorted(hb, acuan.values.astype("datetime64[ns]"), side="left")
    b["tau"] = pd.NaT
    ok = pos < len(hb)
    b.loc[ok, "tau"] = hb[pos[ok]]
    b["tau"] = pd.to_datetime(b["tau"])
    hari_kerja = b["waktu"].dt.dayofweek < 5
    b["digeser"] = b["tau"] != b["waktu"].dt.normalize()
    b["jendela"] = np.select(
        [~hari_kerja, b["digeser"] & (jam < batas), jam >= batas, jam < 9, jam < 12],
        ["akhir pekan", "libur bursa", "malam 16-24", "pra-buka 00-09", "sesi 1 09-12"], "sesi 2 12-16")
    b["laporan_pasar"] = b["judul"].astype(str).str.contains(POLA_LAPORAN_PASAR, case=False, regex=True)
    return b


def muat_berita(hari_bursa):
    """Artikel yang dipakai: relevan, bukan kurs valas, dan punya hari informasi dalam data harga."""
    b = muat_berita_mentah(hari_bursa)
    return b[b["relevan"] & ~b["kurs"] & b["tau"].notna()].copy()


def kelas_dominan(g):
    """Label IndoBERT terbanyak pada satu hari; bila seri, tanda rata-rata skor (ambang +-0,2)."""
    c = g["sentiment_pred"].value_counts()
    top = c[c == c.max()].index
    if len(top) == 1:
        return top[0]
    m = g["sentiment_score"].mean()
    return "Positive" if m > 0.2 else ("Negative" if m < -0.2 else "Neutral")


def harian(b, idx):
    g = b.groupby("tau")
    return pd.DataFrame({"S": g["sentiment_score"].mean(), "n": g.size()}).reindex(idx)


def korelasi(S, R):
    m = pd.DataFrame({"S": S, "R": R}).dropna()
    if len(m) < 15:
        return None
    pr, pp = stats.pearsonr(m["S"], m["R"])
    sr, sp = stats.spearmanr(m["S"], m["R"])
    return {"n": len(m), "pearson": pr, "p_pearson": pp, "spearman": sr, "p_spearman": sp}


def rq1_lag(px, b, latih):
    idx = px["tanggal"]
    rows = []
    seri = {"gabungan": b, **{s: b[b["sumber"] == s] for s in SUMBER},
            "laporan pasar": b[b["laporan_pasar"]], "bukan laporan pasar": b[~b["laporan_pasar"]]}
    for nama, sub in seri.items():
        S = harian(sub, idx)["S"].values
        for k in [-2, -1, 0, 1, 2, 3]:
            x = korelasi(np.where(latih, S, np.nan), px["r"].shift(-k).values)
            if x:
                rows.append({"seri": nama, "lag": k, **x})
    res = pd.DataFrame(rows)
    res["q_BH"] = multipletests(res["p_pearson"], method="fdr_bh")[1]
    res.round(4).to_csv(OUT / "rq1_korelasi_lag.csv", index=False)
    print("RQ1 - korelasi sentimen vs return (hari berberita, data latih)")
    print(res.pivot(index="seri", columns="lag", values="pearson").round(3).to_string())

    rows = []
    for jendela, sub in b[b["tau"] <= pd.Timestamp(TRAIN_END)].groupby("jendela"):
        S = harian(sub, idx)["S"].values
        for nama, kolom, k in [("r hari sebelum tau", "r", -1), ("gap hari tau", "gap", 0),
                               ("intraday hari tau", "intraday", 0), ("r hari tau", "r", 0),
                               ("r hari tau+1", "r", 1)]:
            x = korelasi(S, px[kolom].shift(-k).values)
            if x:
                rows.append({"jendela": jendela, "artikel": len(sub), "target": nama, **x})
    jam = pd.DataFrame(rows)
    jam.round(4).to_csv(OUT / "rq1_korelasi_jam_terbit.csv", index=False)
    print("\nRQ1 - korelasi per jendela jam terbit (Pearson)")
    print(jam.pivot(index="jendela", columns="target", values="pearson").round(3).to_string())


def rq2_berita_vs_tanpa(px, b, latih):
    idx = px["tanggal"]
    d = harian(b, idx)
    ada = (d["n"].fillna(0) > 0).values
    px = px.assign(ada_berita=ada.astype(int), n_berita=d["n"].fillna(0).values)
    a, t = px.loc[ada, "r"].dropna(), px.loc[~ada, "r"].dropna()

    uji = {
        "jumlah hari": (len(a), len(t), np.nan, ""),
        "rata-rata return %": (a.mean() * 100, t.mean() * 100,
                               stats.ttest_ind(a, t, equal_var=False).pvalue, "Welch t"),
        "median return %": (a.median() * 100, t.median() * 100, stats.mannwhitneyu(a, t).pvalue, "Mann-Whitney"),
        "rata-rata |return| %": (a.abs().mean() * 100, t.abs().mean() * 100,
                                 stats.mannwhitneyu(a.abs(), t.abs()).pvalue, "Mann-Whitney"),
        "simpangan baku return %": (a.std() * 100, t.std() * 100,
                                    stats.levene(a, t, center="median").pvalue, "Brown-Forsythe"),
        "distribusi return": (np.nan, np.nan, stats.ks_2samp(a, t).pvalue, "Kolmogorov-Smirnov"),
        "rentang high-low %": (px.loc[ada, "rentang"].mean() * 100, px.loc[~ada, "rentang"].mean() * 100,
                               stats.mannwhitneyu(px.loc[ada, "rentang"].dropna(),
                                                  px.loc[~ada, "rentang"].dropna()).pvalue, "Mann-Whitney"),
        "volume abnormal (log)": (px.loc[ada, "vol_abnormal"].mean(), px.loc[~ada, "vol_abnormal"].mean(),
                                  stats.mannwhitneyu(px.loc[ada, "vol_abnormal"].dropna(),
                                                     px.loc[~ada, "vol_abnormal"].dropna()).pvalue, "Mann-Whitney"),
    }
    tabel = pd.DataFrame([{"ukuran": k, "hari berita": v[0], "hari tanpa berita": v[1], "p": v[2], "uji": v[3]}
                          for k, v in uji.items()])
    tabel.round(4).to_csv(OUT / "rq2_berita_vs_tanpa.csv", index=False)
    print("\nRQ2 - hari dengan vs tanpa berita (seluruh periode)")
    print(tabel.round(4).to_string(index=False))

    # Regresi |r| (bps) dengan kontrol volatilitas sebelumnya dan hari, Newey-West lag 5
    dow = pd.get_dummies(px["tanggal"].dt.dayofweek, prefix="dow", drop_first=True).astype(float)
    pra = b[b["tau"] != b["waktu"].dt.normalize()]
    ada_pra = (harian(pra, idx)["n"].fillna(0) > 0).astype(float).values
    reg = []
    for nama, x in [("semua berita", ada.astype(float)), ("berita pra-sesi (terbit saat bursa tutup)", ada_pra)]:
        X = sm.add_constant(pd.concat([pd.Series(x, name="berita"), px[["abs_r_prev", "vol20_prev"]], dow],
                                      axis=1)).dropna()
        f = sm.OLS(px.loc[X.index, "abs_r"] * 1e4, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        reg.append({"dummy": nama, "koef_bps": f.params["berita"], "p": f.pvalues["berita"], "n": int(f.nobs)})
    reg = pd.DataFrame(reg)
    reg.round(4).to_csv(OUT / "rq2_regresi_abs_return.csv", index=False)
    print("\nRegresi |return| dengan kontrol (bps)")
    print(reg.round(4).to_string(index=False))

    # Kelas sentimen dominan per hari
    kelas = b.groupby("tau").apply(kelas_dominan).reindex(idx).fillna("Tanpa berita").values
    rows = []
    for k in ["Positive", "Neutral", "Negative", "Tanpa berita"]:
        x = px.loc[kelas == k, "r"].dropna()
        rows.append({"kelas": k, "n": len(x), "rata2_return_%": x.mean() * 100,
                     "ik95_%": 1.96 * x.std() / np.sqrt(len(x)) * 100, "%_naik": (x > 0).mean() * 100,
                     "%_turun": (x < 0).mean() * 100, "rata2_turun_%": x[x < 0].mean() * 100,
                     "rata2_naik_%": x[x > 0].mean() * 100})
    kl = pd.DataFrame(rows)
    pos, neg = px.loc[kelas == "Positive", "r"].dropna(), px.loc[kelas == "Negative", "r"].dropna()
    kl.round(4).to_csv(OUT / "rq2_return_per_kelas.csv", index=False)
    print("\nReturn per kelas sentimen dominan")
    print(kl.round(3).to_string(index=False))
    print(f"Positif vs negatif: Mann-Whitney p = {stats.mannwhitneyu(pos, neg).pvalue:.4g}; "
          f"Kruskal-Wallis 3 kelas p = "
          f"{stats.kruskal(*[px.loc[kelas == k, 'r'].dropna() for k in ['Positive', 'Neutral', 'Negative']]).pvalue:.4g}")

    # Studi peristiwa: |return| hari tau+k setelah berita pra-sesi, relatif rata-rata data latih
    basis = px.loc[latih, "abs_r"].mean()
    posisi = np.where((ada_pra > 0) & latih)[0]
    es = [{"k": k, "rasio_abs_return": np.nanmean([px["abs_r"].iloc[i + k] for i in posisi if i + k < len(px)]) / basis}
          for k in range(6)]
    pd.DataFrame(es).round(4).to_csv(OUT / "rq2_studi_peristiwa.csv", index=False)
    print("\nStudi peristiwa |return| setelah berita pra-sesi (1,00 = rata-rata):",
          ", ".join(f"t+{e['k']}: {e['rasio_abs_return']:.3f}" for e in es))


def profil_korpus(px, mentah, b):
    """Angka profil korpus untuk Bab III (Tabel profil korpus, cakupan, duplikasi, label)."""
    idx = px["tanggal"]
    pakai = mentah[mentah["relevan"] & ~mentah["kurs"]]
    rows = []
    for s in SUMBER + ["total"]:
        m = mentah if s == "total" else mentah[mentah["sumber"] == s]
        p = pakai if s == "total" else pakai[pakai["sumber"] == s]
        rows.append({"sumber": s, "artikel": len(m), "relevan": int(m["relevan"].sum()),
                     "kurs_dibuang": int((m["relevan"] & m["kurs"]).sum()), "dipakai": len(p),
                     "dalam_rentang_harga": int(p["tau"].notna().sum()),
                     "digeser": int(p["digeser"].sum()), "pct_digeser": p["digeser"].mean() * 100,
                     "tanggal_awal": m["waktu"].min().date(), "tanggal_akhir": m["waktu"].max().date(),
                     "pct_sebut_sekali": (p["n_mention"] == 1).mean() * 100,
                     "pct_laporan_pasar": p["laporan_pasar"].mean() * 100})
    pd.DataFrame(rows).round(2).to_csv(OUT / "profil_jumlah_artikel.csv", index=False)
    print("\nPROFIL KORPUS"); print(pd.DataFrame(rows).round(1).to_string(index=False))

    jam16 = pakai.assign(jam_16=pakai["waktu"].dt.hour == 16).groupby(["sumber", "jam_16"])["laporan_pasar"].mean() * 100
    jam16.round(1).unstack().rename(columns={True: "pct_laporan_pasar_jam16", False: "pct_laporan_pasar_jam_lain"}) \
        .to_csv(OUT / "profil_laporan_pasar_jam16.csv")
    print("Judul laporan pasar (%), terbit 16.00-16.59 vs jam lain:"); print(jam16.round(1).unstack().to_string())

    tahun = pd.crosstab(b["tau"].dt.year, b["sumber"], margins=True, margins_name="total")
    tahun.to_csv(OUT / "profil_artikel_per_tahun.csv")
    print(tahun.to_string())

    n = pd.DataFrame({s: harian(b[b["sumber"] == s], idx)["n"].fillna(0).values for s in SUMBER})
    n["gabungan"] = harian(b, idx)["n"].fillna(0).values
    latih = (idx <= pd.Timestamp(TRAIN_END)).values
    cak = []
    for s in SUMBER + ["gabungan"]:
        ada = n[s] > 0
        cak.append({"seri": s, "hari_berberita": int(ada.sum()), "pct": ada.mean() * 100,
                    "pct_latih": ada[latih].mean() * 100, "hari_berberita_uji": int(ada[~latih].sum()),
                    "artikel_per_hari_berberita": n.loc[ada, s].mean(), "maks": int(n[s].max())})
    pd.DataFrame(cak).round(2).to_csv(OUT / "profil_cakupan_hari.csv", index=False)
    jumlah_media = (n[SUMBER] > 0).sum(axis=1)
    irisan = ((n["cnbc"] > 0) & (n["bisnis"] > 0)).sum() / (n["cnbc"] > 0).sum() * 100
    print(pd.DataFrame(cak).round(2).to_string(index=False))
    print("Hari menurut jumlah media:", jumlah_media.value_counts().sort_index().to_dict(),
          f"| hari CNBC yang juga ada Bisnis: {irisan:.1f}%")

    label = pd.crosstab(b["sumber"], b["sentiment_pred"], normalize="index") * 100
    label.round(1).to_csv(OUT / "profil_label_prediksi_per_media.csv")
    print("Label prediksi IndoBERT per media (%):"); print(label.round(1).to_string())

    S = pd.DataFrame({s: harian(b[b["sumber"] == s], idx)["S"].values for s in SUMBER})
    kor = []
    for a, c in [("cnbc", "bisnis"), ("cnbc", "kontan"), ("bisnis", "kontan")]:
        m = S[[a, c]].dropna()
        kor.append({"pasangan": f"{a}-{c}", "hari_bersama": len(m), "pearson": m.corr().iloc[0, 1]})
    pd.DataFrame(kor).round(3).to_csv(OUT / "profil_korelasi_antarmedia.csv", index=False)
    print("Korelasi skor harian antarmedia:", pd.DataFrame(kor).round(3).to_dict("records"))

    c = mentah[mentah["sumber"] == "cnbc"]
    cocok = (c["sentiment_pred"] == c["sentiment_manual"]).mean() * 100
    print(f"CNBC: label prediksi IndoBERT cocok dengan label manual {cocok:.1f}% (in-sample)")
    pd.DataFrame([{"cnbc_pred_cocok_manual_pct": cocok}]).round(2).to_csv(OUT / "profil_cnbc_insample.csv", index=False)


def duplikasi(mentah, ambang=0.8):
    """Artikel hampir identik: TF-IDF cosine isi berita >= ambang, selisih publikasi <= 1 hari."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    d = mentah.reset_index(drop=True)
    teks = (d["judul"].astype(str) + " " + d["body"].astype(str).str[:1500]).str.lower()
    X = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True).fit_transform(teks)
    hari = d["waktu"].values.astype("datetime64[D]").astype(int)
    pasang = []
    for i in range(len(d)):
        j = np.where((np.abs(hari - hari[i]) <= 1) & (np.arange(len(d)) > i))[0]
        if len(j):
            sim = cosine_similarity(X[i], X[j]).ravel()
            for k, v in zip(j[sim >= ambang], sim[sim >= ambang]):
                pasang.append({"i": i, "j": int(k), "sim": v, "sumber_i": d["sumber"][i], "sumber_j": d["sumber"][k],
                               "judul_i": d["judul"][i], "judul_j": d["judul"][k]})
    p = pd.DataFrame(pasang)
    p.to_csv(OUT / "profil_duplikasi.csv", index=False)
    lintas = int((p["sumber_i"] != p["sumber_j"]).sum()) if len(p) else 0
    print(f"\nArtikel hampir identik (cosine >= {ambang}): {len(p)} pasang, {lintas} lintas media; "
          f"isi identik persis: {int(d['body'].duplicated().sum())}; URL ganda: {int(d['url'].duplicated().sum())}; "
          f"judul ganda: {int(d['judul'].duplicated().sum())}")


def korelasi_tambahan(px, b, mentah, latih):
    """Pembanding cara pengisian hari kosong dan label manual CNBC (Bab IV 4.1-4.2)."""
    idx = px["tanggal"]
    rows = []
    for nama, sub in [("gabungan", b), ("cnbc", b[b["sumber"] == "cnbc"])]:
        S = harian(sub, idx)["S"]
        isi = {"hari berberita saja": S, "zero-fill": S.fillna(0),
               "ffill + rata-rata 3 hari": S.ffill().fillna(0).rolling(3, min_periods=1).mean()}
        for cara, ser in isi.items():
            x = korelasi(np.where(latih, ser.values, np.nan), px["r"].values)
            rows.append({"seri": nama, "pengisian": cara, **x})
    c = mentah[(mentah["sumber"] == "cnbc") & mentah["tau"].notna()].copy()
    c["skor_manual"] = c["sentiment_manual"].map({"Positive": 1, "Neutral": 0, "Negative": -1})
    Sm = c.groupby("tau")["skor_manual"].mean().reindex(idx).values
    rows.append({"seri": "cnbc (label manual)", "pengisian": "hari berberita saja",
                 **korelasi(np.where(latih, Sm, np.nan), px["r"].values)})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(OUT / "rq1_korelasi_pengisian_dan_label_manual.csv", index=False)
    print("\nKorelasi lag 0 menurut cara pengisian hari kosong (data latih)")
    print(t[["seri", "pengisian", "n", "pearson", "p_pearson"]].round(4).to_string(index=False))

    if FILE_DATASET_CNBC.exists():
        j = pd.read_csv(FILE_DATASET_CNBC)
        if {"S_weighted", "S_simple_avg"} <= set(j.columns):
            beda = float(np.nanmax(np.abs(j["S_weighted"] - j["S_simple_avg"])))
            print(f"Dataset jurnal: selisih maksimum S_weighted vs S_simple_avg = {beda:.2e} (S2 = S3)")
            pd.DataFrame([{"selisih_maks_S2_S3": beda}]).to_csv(OUT / "rq1_cek_S2_sama_S3.csv", index=False)


def uji_jam_penutupan(px, latih):
    """Uji ketahanan RQ1: batas hari informasi mengikuti jam penutupan BEI per era (15.00 WIB s.d. 31 Mar 2023)."""
    idx = px["tanggal"]
    m = muat_berita_mentah(idx, batas_per_era=True)
    b = m[m["relevan"] & ~m["kurs"] & m["tau"].notna()].copy()
    asli = pd.read_csv(OUT / "rq1_korelasi_lag.csv").query("seri == 'gabungan'").set_index("lag")["pearson"]
    rows = []
    S = harian(b, idx)["S"].values
    for k in [-2, -1, 0, 1, 2, 3]:
        x = korelasi(np.where(latih, S, np.nan), px["r"].shift(-k).values)
        rows.append({"bagian": "lag gabungan", "kelompok": f"lag {k}", "pearson_batas_16": asli.get(k, np.nan),
                     "n": x["n"], "pearson_batas_per_era": x["pearson"], "p": x["p_pearson"]})
    for jendela, sub in b[b["tau"] <= pd.Timestamp(TRAIN_END)].groupby("jendela"):
        Sj = harian(sub, idx)["S"].values
        for nama, k in [("r hari sebelum tau", -1), ("r hari tau", 0)]:
            x = korelasi(Sj, px["r"].shift(-k).values)
            if x:
                rows.append({"bagian": "jam terbit", "kelompok": f"{jendela} | {nama}", "n": x["n"],
                             "pearson_batas_per_era": x["pearson"], "p": x["p_pearson"]})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(OUT / "rq1_uji_jam_penutupan_per_era.csv", index=False)
    pindah = int((m["tau"] != muat_berita_mentah(idx)["tau"]).sum())
    print(f"\nUji ketahanan batas per era ({JAM_CUTOFF_PANDEMI} WIB sebelum {AKHIR_JAM_PANDEMI}): "
          f"{pindah} artikel berpindah hari informasi")
    print(t.round(3).to_string(index=False))


def kelas_pra_sesi(px, b):
    """Return per kelas sentimen dominan, hanya berita yang terbit saat bursa tutup (Gambar 4.4b)."""
    idx = px["tanggal"]
    pra = b[b["digeser"]]
    kelas = pra.groupby("tau").apply(kelas_dominan).reindex(idx).fillna("Tanpa berita").values
    rows = []
    for k in ["Positive", "Neutral", "Negative", "Tanpa berita"]:
        x = px.loc[kelas == k, "r"].dropna()
        rows.append({"kelas": k, "n": len(x), "rata2_return_%": x.mean() * 100,
                     "ik95_%": 1.96 * x.std() / np.sqrt(len(x)) * 100})
    pos, neg = px.loc[kelas == "Positive", "r"].dropna(), px.loc[kelas == "Negative", "r"].dropna()
    t = pd.DataFrame(rows)
    t.round(4).to_csv(OUT / "rq2_return_per_kelas_pra_sesi.csv", index=False)
    print("\nReturn per kelas, hanya berita pra-sesi"); print(t.round(3).to_string(index=False))
    print(f"Positif vs negatif (pra-sesi): Mann-Whitney p = {stats.mannwhitneyu(pos, neg).pvalue:.4f}")


def main():
    px = muat_harga()
    px = px[px["tanggal"] >= pd.Timestamp(MULAI_DATA)].reset_index(drop=True)
    mentah = muat_berita_mentah(px["tanggal"])
    b = mentah[mentah["relevan"] & ~mentah["kurs"] & mentah["tau"].notna()].copy()
    latih = (px["tanggal"] <= pd.Timestamp(TRAIN_END)).values
    print(f"{len(px)} hari bursa, {len(b)} artikel relevan non-kurs, data latih {latih.sum()} hari\n")
    profil_korpus(px, mentah, b)
    duplikasi(mentah)
    rq1_lag(px, b, latih)
    korelasi_tambahan(px, b, mentah, latih)
    uji_jam_penutupan(px, latih)
    rq2_berita_vs_tanpa(px, b, latih)
    kelas_pra_sesi(px, b)
    print("\nTersimpan di:", OUT)


if __name__ == "__main__":
    main()
