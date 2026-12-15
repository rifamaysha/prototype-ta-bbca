"""
Menyiapkan data ringkas untuk prototype Streamlit dari hasil penelitian.

Dijalankan sekali dari folder prototype/ (butuh folder hasil/ dan outputs_final/ di folder induk):
    python siapkan_data.py

Tidak ada model yang dilatih ulang. Semua angka diambil apa adanya dari outputs_final/,
hanya nama skenario disesuaikan dengan naskah TA:
    kode S1 -> S1 (harga + musiman)
    kode S4 -> S2 (+ sentimen)
    kode S5 -> S3 (+ IHSG)
    kode S6 -> S4 (+ sentimen + IHSG)
Isi lengkap artikel berita TIDAK disalin; yang disimpan hanya tanggal, judul, tautan, dan skor.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parent.parent
OUT = AKAR / "outputs_final"
RQ = OUT / "analisis_berita_harga"
DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(exist_ok=True)

KODE_KE_NASKAH = {"S1": "S1", "S4": "S2", "S5": "S3", "S6": "S4", "RW": "RW"}
LABEL = {"Positive": "Positif", "Neutral": "Netral", "Negative": "Negatif"}
MEDIA = {"cnbc": "CNBC Indonesia", "bisnis": "Bisnis.com", "kontan": "Kontan"}
JAM_CUTOFF = 16  # berita >= 16.00 WIB dihitung ke hari bursa berikutnya


def ganti_skenario(teks):
    return re.sub(r"\bS([1456])\b", lambda m: KODE_KE_NASKAH["S" + m.group(1)], str(teks))


def berita(hari_bursa):
    b = pd.read_excel(AKAR / "hasil" / "berita_bbca_gabungan_sentimen.xlsx", sheet_name="scraped_data")
    relevan = b["relevan_bbca"].astype(str).str.upper().isin(["TRUE", "1"])
    kurs = b["judul"].astype(str).str.contains(r"\bkurs\b", case=False, regex=True)
    waktu = pd.to_datetime(b["waktu_publikasi"], errors="coerce")
    jam = waktu.dt.hour + waktu.dt.minute / 60
    acuan = waktu.dt.normalize() + pd.to_timedelta((jam >= JAM_CUTOFF).astype(int), unit="D")
    hb = np.sort(hari_bursa.values.astype("datetime64[ns]"))
    pos = np.searchsorted(hb, acuan.values.astype("datetime64[ns]"), side="left")
    tau = pd.Series(pd.NaT, index=b.index, dtype="datetime64[ns]")
    ok = pos < len(hb)
    tau[ok] = hb[pos[ok]]
    pakai = relevan & ~kurs & tau.notna()
    manual = b["sentiment_manual"].where(b["sentiment_manual"].astype(str).str.strip().isin(LABEL))
    df = pd.DataFrame({
        "hari_bursa": tau.dt.date,
        "waktu_terbit": waktu.dt.strftime("%Y-%m-%d %H:%M"),
        "media": b["sumber"].map(MEDIA),
        "judul": b["judul"].astype(str).str.strip(),
        "url": b["url"],
        "label": b["sentiment_pred"].map(LABEL),
        "label_manual": manual.map(LABEL),
        "p_positif": b["p_positive"], "p_netral": b["p_neutral"], "p_negatif": b["p_negative"],
        "skor": b["sentiment_score"],
    })[pakai]
    df = df.sort_values(["hari_bursa", "waktu_terbit"]).reset_index(drop=True)
    df.to_csv(DATA / "berita.csv", index=False)
    meta = {"artikel_terkumpul": int(len(b)), "tidak_relevan": int((~relevan).sum()),
            "kurs_dibuang": int((relevan & kurs).sum()), "artikel_dipakai": int(len(df))}
    pd.Series(meta).to_json(DATA / "meta.json", indent=1)
    print(f"berita.csv: {len(df)} artikel, {df['hari_bursa'].nunique()} hari berita")


def harian():
    d = pd.read_csv(OUT / "dataset_model_gabungan.csv", parse_dates=["tanggal"])
    h = d[["tanggal", "open", "high", "low", "close", "volume", "return",
           "n_gabungan", "sent_gabungan", "S_decay", "has_news", "ihsg", "ret_ihsg"]].rename(
        columns={"n_gabungan": "n_berita", "sent_gabungan": "skor_harian"})
    h.to_csv(DATA / "harian.csv", index=False)
    print(f"harian.csv: {len(h)} hari bursa")
    return h["tanggal"]


def prediksi():
    p = pd.read_csv(OUT / "final_predictions.csv")
    p = p.rename(columns={f"pred_{k}": v for k, v in KODE_KE_NASKAH.items()})
    p.to_csv(DATA / "prediksi_uji.csv", index=False)

    m = pd.read_csv(OUT / "final_test_results.csv")
    m["skenario"] = m["skenario"].map(KODE_KE_NASKAH)
    m.to_csv(DATA / "metrik_uji.csv", index=False)

    w = pd.read_csv(OUT / "wfv_summary.csv")
    w["skenario"] = w["skenario"].map(KODE_KE_NASKAH)
    w.to_csv(DATA / "wfv_ringkas.csv", index=False)

    f = pd.read_csv(OUT / "wfv_results.csv")
    f["skenario"] = f["skenario"].map(KODE_KE_NASKAH)
    f.to_csv(DATA / "wfv_fold.csv", index=False)

    dm = pd.read_csv(OUT / "diebold_mariano_results.csv")
    dm["perbandingan"] = dm["perbandingan"].map(ganti_skenario)
    dm.to_csv(DATA / "dm.csv", index=False)

    e = pd.read_csv(OUT / "error_hari_berita.csv")
    e["skenario"] = e["skenario"].map(KODE_KE_NASKAH)
    e.to_csv(DATA / "error_hari_berita.csv", index=False)
    print("prediksi_uji.csv, metrik_uji.csv, wfv_ringkas.csv, wfv_fold.csv, dm.csv, error_hari_berita.csv")


def analisis():
    for nama in ["rq1_korelasi_lag", "rq1_korelasi_jam_terbit", "rq2_berita_vs_tanpa",
                 "rq2_regresi_abs_return", "rq2_return_per_kelas", "rq2_studi_peristiwa"]:
        pd.read_csv(RQ / f"{nama}.csv").to_csv(DATA / f"{nama}.csv", index=False)
    pd.read_csv(OUT / "validasi_confusion_matrix.csv").to_csv(DATA / "validasi_confusion_matrix.csv", index=False)
    pd.read_csv(OUT / "validasi_indobert_bisnis_kontan.csv").to_csv(DATA / "validasi_bisnis_kontan.csv", index=False)
    print("file RM1, RM2, dan validasi IndoBERT disalin")


if __name__ == "__main__":
    hb = harian()
    berita(hb)
    prediksi()
    analisis()
