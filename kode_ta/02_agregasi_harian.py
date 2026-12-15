"""
Agregasi skor sentimen per hari bursa untuk tiap sumber dan gabungannya.

- Berita yang terbit >= 16:00 WIB atau di hari libur dihitung ke hari bursa berikutnya.
- Skor harian = rata-rata sentiment_score (p_positive - p_negative).
- Hari tanpa berita diisi forward-fill, lalu dirata-rata bergulir 3 hari.
"""
import numpy as np
import pandas as pd

from config import FILE_BERITA_SENTIMEN, FILE_OHLCV, FILE_SENTIMEN_HARIAN, JAM_CUTOFF, SUMBER

FILTER_RELEVAN = True
BUANG_KURS = True     # berita kurs valas ("Kurs Dolar di BCA, BRI, ...") bukan berita BBCA
ROLL = 3


def baca_ohlcv(path):
    df = pd.read_excel(path)
    kol_tgl = next((c for c in df.columns if str(c).strip().lower() in ("date", "tanggal")), df.columns[0])
    df = df.rename(columns={kol_tgl: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    return df.dropna(subset=["Date"]).drop_duplicates("Date").sort_values("Date").reset_index(drop=True)


def ke_hari_bursa(berita, hari_bursa):
    waktu = pd.to_datetime(berita["waktu_publikasi"], errors="coerce")
    tgl = pd.to_datetime(berita["tanggal_publikasi"], errors="coerce").dt.normalize()
    setelah_tutup = waktu.notna() & ((waktu - waktu.dt.normalize()) >= pd.Timedelta(f"{JAM_CUTOFF}:00"))
    acuan = tgl + pd.to_timedelta(setelah_tutup.astype(int), unit="D")

    hb = hari_bursa.values
    pos = np.searchsorted(hb, acuan.values.astype("datetime64[ns]"), side="left")
    hasil = pd.Series(pd.NaT, index=berita.index, dtype="datetime64[ns]")
    ok = acuan.notna().values & (pos < len(hb))
    hasil[ok] = hb[pos[ok]]
    return hasil


def main():
    ohlcv = baca_ohlcv(FILE_OHLCV)
    print(f"OHLCV: {len(ohlcv)} hari bursa ({ohlcv.Date.min().date()} - {ohlcv.Date.max().date()})")

    b = pd.read_excel(FILE_BERITA_SENTIMEN, sheet_name="scraped_data")
    print(f"Berita: {len(b)} artikel")
    if FILTER_RELEVAN:
        b = b[b["relevan_bbca"].astype(str).str.upper().isin(["TRUE", "1"])].copy()
    if BUANG_KURS:
        kurs = b["judul"].astype(str).str.contains(r"\bkurs\b", case=False, regex=True)
        b = b[~kurs].copy()
        print(f"Artikel kurs dibuang: {int(kurs.sum())}")
    print(f"Artikel dipakai: {len(b)}")

    b["Date"] = ke_hari_bursa(b, ohlcv["Date"])
    b = b.dropna(subset=["Date", "sentiment_score"])

    out = ohlcv.copy()
    for s in SUMBER + ["gabungan"]:
        g = b if s == "gabungan" else b[b["sumber"] == s]
        harian = g.groupby("Date")["sentiment_score"].agg(["mean", "size"])
        harian.columns = [f"sent_{s}", f"n_{s}"]
        out = out.merge(harian, left_on="Date", right_index=True, how="left")
        out[f"n_{s}"] = out[f"n_{s}"].fillna(0).astype(int)
        out[f"sent_{s}_ffill_roll3"] = (out[f"sent_{s}"].ffill().fillna(0)
                                        .rolling(ROLL, min_periods=1).mean().round(4))
        out[f"sent_{s}"] = out[f"sent_{s}"].round(4)

    out.to_csv(FILE_SENTIMEN_HARIAN, index=False)

    periode = out[(out.Date >= b.Date.min()) & (out.Date <= b.Date.max())]
    print(f"\nCakupan hari bursa ({len(periode)} hari):")
    for s in SUMBER + ["gabungan"]:
        n_hari = (periode[f"n_{s}"] > 0).sum()
        print(f"  {s:9} {n_hari:5d} hari ({n_hari / len(periode):.1%})  {periode[f'n_{s}'].sum():5d} artikel")
    print("Tersimpan:", FILE_SENTIMEN_HARIAN)


if __name__ == "__main__":
    main()
