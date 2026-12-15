import numpy as np
import streamlit as st

import data
import ui

h = data.harian()
m = data.meta()
n_hari = len(h)
n_berita = int(h["has_news"].sum())


def garis_harga_svg(close, lebar=640, tinggi=300):
    """Garis harga penutupan BBCA asli (rata-rata mingguan) sebagai hiasan hero."""
    y = close.rolling(5).mean().dropna().to_numpy()[::3]
    x = np.linspace(0, lebar, len(y))
    yy = tinggi - (y - y.min()) / (y.max() - y.min()) * (tinggi * 0.82) - tinggi * 0.06
    titik = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, yy))
    return (f'<svg class="garis-harga" viewBox="0 0 {lebar} {tinggi}" preserveAspectRatio="none">'
            '<defs><linearGradient id="gh" x1="0" x2="1"><stop offset="0" stop-color="#FFFFFF" stop-opacity="0.15"/>'
            '<stop offset="1" stop-color="#FFE7B8" stop-opacity="0.95"/></linearGradient></defs>'
            f'<polyline points="{titik}" fill="none" stroke="url(#gh)" stroke-width="2.2" stroke-linejoin="round"/></svg>')


st.markdown(
    f"""
<div class="hero">
  <div class="logo"><img src="data:image/png;base64,{ui.gambar_b64('logo_white.png')}">
    <div><b>Fakultas Informatika</b><span>School of Computing</span></div></div>
  <h1>Prediksi Harga Saham Blue-Chip Indonesia menggunakan Model LSTM dengan Integrasi Sentimen Berita Keuangan Berbasis IndoBERT</h1>
  <div class="nama">Rifa Mayshakori · 103052300087</div>
  <div class="pemb">Pembimbing: Dr. Putu Harry Gunawan, S.Si., M.Si., M.Sc.</div>
  <div class="pill">Prototype Tugas Akhir · S1 Sains Data {ui.ikon('panah', 16, '#FFFFFF')}</div>
  {garis_harga_svg(h['close'])}
</div>
""",
    unsafe_allow_html=True,
)

st.write("")
k1, k2, k3, k4 = st.columns(4)
with k1:
    ui.kartu(ui.angka_id(m["artikel_terkumpul"], 0), "artikel terkumpul dari CNBC Indonesia, Bisnis.com, dan Kontan")
with k2:
    ui.kartu(ui.angka_id(m["artikel_dipakai"], 0), "artikel relevan BBCA dipakai setelah penyaringan", "putih")
with k3:
    ui.kartu(ui.angka_id(n_hari, 0), "hari bursa, 4 Jan 2021 – 30 Des 2025", "putih")
with k4:
    ui.kartu(f"{ui.angka_id(100 * n_berita / n_hari)}%", f"hari bursa memiliki setidaknya satu berita ({ui.angka_id(n_berita, 0)} hari)", "putih")

ui.judul_bagian("Yang ingin diketahui",
                "Apakah prediksi LSTM berbeda dari random walk, dan apakah berita mengubahnya? "
                "Pertanyaan ini dipecah menjadi empat rumusan masalah.")

RM = [
    ("RM 1", "Waktu hubungan", "Bagaimana hubungan skor sentimen berita dengan return BBCA pada lag −2 sampai 3 hari bursa, "
     "dengan memperhitungkan waktu publikasi?", "views/analisis.py"),
    ("RM 2", "Hari berberita", "Bagaimana perbedaan return, besaran pergerakan, volatilitas, dan distribusi return "
     "antara hari dengan dan tanpa berita?", "views/analisis.py"),
    ("RM 3", "Prediksi t+5", "Bagaimana error empat skenario LSTM dibandingkan random walk, dan apakah sentimen "
     "dan IHSG mengubah error tersebut?", "views/prediksi.py"),
    ("RM 4", "Error per hari", "Bagaimana error prediksi pada hari asal prediksi yang memiliki dan tidak memiliki berita?",
     "views/prediksi.py"),
]
kol = st.columns(4)
for k, (kode, topik, tanya, hal) in zip(kol, RM):
    with k:
        ui.kartu_rm(kode, topik, tanya)
        st.page_link(hal, label="Lihat hasil", icon=":material/arrow_forward:")

ui.judul_bagian("Alur penelitian")
ALUR = [
    ("koran", "Data", "harga BBCA, IHSG, berita tiga media"),
    ("otak", "Sentimen", "skor IndoBERT per artikel"),
    ("kalender", "Selaras", "hari informasi τ, batas 16.00 WIB"),
    ("jam", "Tahap 1", "analisis berita dan harga (RM1, RM2)"),
    ("grafik", "Tahap 2", "LSTM vs random walk (RM3, RM4)"),
]
kol = st.columns(5)
for i, (k, (ik, judul, sub)) in enumerate(zip(kol, ALUR), 1):
    with k:
        ui.alur(i, ik, judul, sub)
ui.catatan("Semua keputusan rancangan hanya memakai data latih (s.d. Juni 2025). "
           "Uji akhir Juli–Desember 2025 tidak disentuh sampai evaluasi.")

ui.judul_bagian("Isi prototype")
c1, c2, c3, c4 = st.columns(4)
ISI = [
    (c1, "views/berita.py", "Berita & Sentimen", f"Telusuri {ui.angka_id(m['artikel_dipakai'], 0)} artikel per hari bursa beserta label dan skor IndoBERT."),
    (c2, "views/indobert.py", "Coba IndoBERT", "Tempel judul atau paragraf berita, lihat label dan probabilitasnya."),
    (c3, "views/analisis.py", "Berita & Harga", "Korelasi lag, jam terbit, dan perbandingan hari berita (RM1–RM2)."),
    (c4, "views/prediksi.py", "Prediksi LSTM", "Prediksi uji akhir S1–S4 vs random walk, uji Diebold–Mariano (RM3–RM4)."),
]
for k, hal, judul, ket in ISI:
    with k:
        with st.container(border=True):
            st.markdown(f"**{judul}**")
            st.markdown(f'<div class="teks-redup">{ket}</div>', unsafe_allow_html=True)
            st.page_link(hal, label="Buka", icon=":material/arrow_forward:")
