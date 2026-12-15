import datetime as dt

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data
import ui

b = data.berita()
h = data.harian()

ui.judul_halaman(
    "Berita & Sentimen",
    "Setiap artikel diberi skor IndoBERT, lalu dipetakan ke hari bursa tempat informasinya dapat tercermin "
    "pada harga penutupan (hari informasi τ).",
    kicker="Data penelitian",
)

awal_data, akhir_data = h["tanggal"].min().date(), h["tanggal"].max().date()
f1, f2, f3 = st.columns([1.3, 1.4, 1.3])
with f1:
    rentang = st.date_input("Rentang hari bursa", value=(dt.date(2025, 10, 1), akhir_data),
                            min_value=awal_data, max_value=akhir_data, format="DD/MM/YYYY")
with f2:
    media = st.pills("Media", ["CNBC Indonesia", "Bisnis.com", "Kontan"], selection_mode="multi",
                     default=["CNBC Indonesia", "Bisnis.com", "Kontan"])
with f3:
    label = st.pills("Label IndoBERT", ["Positif", "Netral", "Negatif"], selection_mode="multi",
                     default=["Positif", "Netral", "Negatif"])
cari = st.text_input("Cari kata di judul", placeholder="contoh: dividen, laba, stock split")

if not isinstance(rentang, tuple) or len(rentang) != 2:
    st.info("Pilih tanggal awal dan akhir.")
    st.stop()
mulai, selesai = map(np.datetime64, rentang)

hh = h[(h["tanggal"] >= mulai) & (h["tanggal"] <= selesai)]
bb = b[(b["hari_bursa"] >= mulai) & (b["hari_bursa"] <= selesai) & b["media"].isin(media) & b["label"].isin(label)]
if cari.strip():
    bb = bb[bb["judul"].str.contains(cari.strip(), case=False, regex=False)]

# Grafik: harga di atas, skor harian di bawah (sumbu x sama, bukan dua sumbu y)
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
fig.add_trace(go.Scatter(x=hh["tanggal"], y=hh["close"], mode="lines", name="Harga penutupan",
                         line=dict(color=ui.WARNA_AKTUAL, width=1.8),
                         hovertemplate="%{x|%d/%m/%Y}<br>Rp%{y:,.0f}<extra></extra>"), row=1, col=1)
warna_bar = np.where(hh["skor_harian"] >= 0, ui.WARNA_LABEL["Positif"], ui.WARNA_LABEL["Negatif"])
fig.add_trace(go.Bar(x=hh["tanggal"], y=hh["skor_harian"], name="Skor harian (hari berberita)",
                     marker_color=warna_bar, marker_line_width=0, opacity=0.85,
                     customdata=hh["n_berita"],
                     hovertemplate="%{x|%d/%m/%Y}<br>skor %{y:.3f}<br>%{customdata} artikel<extra></extra>"),
              row=2, col=1)
fig.add_trace(go.Scatter(x=hh["tanggal"], y=hh["S_decay"], mode="lines", name="S_decay (half-life 3 hari)",
                         line=dict(color=ui.ORANYE, width=1.6),
                         hovertemplate="%{x|%d/%m/%Y}<br>S_decay %{y:.3f}<extra></extra>"), row=2, col=1)
fig.update_yaxes(title_text="Rp", tickformat=",.0f", row=1, col=1)
fig.update_yaxes(title_text="skor", range=[-1, 1], zeroline=True, zerolinecolor="#CFCFCF", row=2, col=1)
fig.update_xaxes(tickformat="%d/%m/%y")
fig.update_layout(height=470, bargap=0.25, hovermode="x unified")
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
st.caption("Grafik memakai seluruh media. Skor harian = rata-rata skor artikel pada hari informasi yang sama; "
           "hari tanpa berita tidak memiliki batang.")

n = len(bb)
k1, k2, k3, k4 = st.columns(4)
with k1:
    ui.kartu(ui.angka_id(n, 0), f"artikel pada {ui.angka_id(bb['hari_bursa'].nunique(), 0)} hari bursa terpilih")
for k, lab in zip((k2, k3, k4), ("Positif", "Netral", "Negatif")):
    with k:
        pers = 100 * (bb["label"] == lab).mean() if n else 0
        ui.kartu(f"{ui.angka_id(pers)}%", f"berlabel {lab.lower()}", "putih")

ui.judul_bagian("Daftar artikel", f"{ui.angka_id(n, 0)} artikel, terbaru di atas.")
tampil = bb.sort_values("waktu_terbit", ascending=False)[
    ["hari_bursa", "waktu_terbit", "media", "judul", "label", "label_manual", "skor", "url"]].fillna({"label_manual": "–"})
st.dataframe(
    tampil, hide_index=True, use_container_width=True, height=440,
    column_config={
        "hari_bursa": st.column_config.DateColumn("Hari τ", format="DD/MM/YY", width="small"),
        "waktu_terbit": st.column_config.DatetimeColumn("Terbit (WIB)", format="DD/MM/YY HH:mm", width="medium"),
        "media": st.column_config.TextColumn("Media", width="small"),
        "judul": st.column_config.TextColumn("Judul", width="large"),
        "label": st.column_config.TextColumn("IndoBERT", width="small"),
        "label_manual": st.column_config.TextColumn("Manual", width="small", help="Hanya untuk 514 artikel CNBC berlabel manual"),
        "skor": st.column_config.NumberColumn("Skor", format="%.3f", width="small", help="p(positif) − p(negatif)"),
        "url": st.column_config.LinkColumn("Tautan", display_text="buka", width="small"),
    },
)

with st.expander("Cara skor dan hari informasi dihitung"):
    st.markdown(
        """
- **Skor artikel** = p(positif) − p(negatif) dari IndoBERT, bernilai −1 sampai 1. Teks panjang dipecah menjadi
  potongan 512 token (stride 128, maksimal 4 potongan), lalu probabilitasnya dirata-rata.
- **Hari informasi τ**: berita yang terbit pukul 16.00 WIB atau lebih, pada akhir pekan, atau saat libur bursa
  dihitung ke hari bursa berikutnya, karena harga penutupan hari itu sudah terbentuk.
- **Skor harian** $S_t$ = rata-rata skor artikel dengan τ = t; `has_news` = 1 bila ada setidaknya satu artikel.
- **Skor meluruh** $D_t = S_t$ bila ada berita pada hari t, selain itu $D_t = 0{,}5^{1/3}\\,D_{t-1}$
  (half-life 3 hari bursa). Hanya memakai masa lalu, sehingga tidak ada kebocoran data.
- Yang dipakai hanya artikel relevan BBCA dan bukan daftar kurs valuta asing.
"""
    )
