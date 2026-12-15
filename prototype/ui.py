"""Gaya visual prototype: mengikuti slide sidang (merah-oranye Telkom University, putih, judul tipis)."""
import base64
from functools import lru_cache
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ASET = Path(__file__).resolve().parent / "assets"

# Palet dari slide: wine -> merah -> oranye
WINE = "#7A1236"
MERAH = "#D7263D"
ORANYE = "#F4874B"
EMAS = "#F2A33A"
TEKS = "#2B2B2B"
REDUP = "#6E6E6E"
GARIS = "#ECE7E7"
GRADIEN = f"linear-gradient(125deg, {WINE} 0%, {MERAH} 55%, {ORANYE} 100%)"

# Warna data
WARNA_SKENARIO = {"S1": "#F4874B", "S2": "#D7263D", "S3": "#A8173A", "S4": "#5C0F2B", "RW": "#8C8C8C"}
WARNA_AKTUAL = "#1F1F1F"
WARNA_LABEL = {"Positif": "#1F8A70", "Netral": "#A3A3A3", "Negatif": "#B3263E"}

NAMA_SKENARIO = {
    "S1": "S1 · harga + musiman",
    "S2": "S2 · + sentimen",
    "S3": "S3 · + IHSG",
    "S4": "S4 · + sentimen + IHSG",
    "RW": "Random walk",
}

IKON = {  # garis sederhana 24x24 (gaya lucide)
    "jam": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "koran": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 8h10M7 12h10M7 16h6"/>',
    "grafik": '<path d="M3 3v18h18"/><path d="m7 15 4-4 3 3 6-6"/>',
    "acak": '<path d="M16 3h5v5"/><path d="M4 20 21 3"/><path d="M21 16v5h-5"/><path d="m15 15 6 6"/><path d="M4 4l5 5"/>',
    "kalender": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 10h18"/>',
    "otak": '<path d="M9 4a3 3 0 0 0-3 3v1a3 3 0 0 0-2 5 3 3 0 0 0 3 4 3 3 0 0 0 5 1V5a3 3 0 0 0-3-1z"/><path d="M15 4a3 3 0 0 1 3 3v1a3 3 0 0 1 2 5 3 3 0 0 1-3 4 3 3 0 0 1-5 1"/>',
    "panah": '<path d="M5 12h14M13 6l6 6-6 6"/>',
}


@lru_cache
def gambar_b64(nama):
    return base64.b64encode((ASET / nama).read_bytes()).decode()


def ikon(nama, ukuran=20, warna="currentColor"):
    return (f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 24 24" fill="none" stroke="{warna}" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{IKON[nama]}</svg>')


CSS = f"""
<style>
@font-face {{ font-family: 'Poppins'; font-weight: 300; font-display: swap; src: url('app/static/fonts/poppins-latin-300-normal.woff2') format('woff2'); }}
@font-face {{ font-family: 'Poppins'; font-weight: 400; font-display: swap; src: url('app/static/fonts/poppins-latin-400-normal.woff2') format('woff2'); }}
@font-face {{ font-family: 'Poppins'; font-weight: 500; font-display: swap; src: url('app/static/fonts/poppins-latin-500-normal.woff2') format('woff2'); }}
@font-face {{ font-family: 'Poppins'; font-weight: 600; font-display: swap; src: url('app/static/fonts/poppins-latin-600-normal.woff2') format('woff2'); }}
@font-face {{ font-family: 'Poppins'; font-weight: 700; font-display: swap; src: url('app/static/fonts/poppins-latin-700-normal.woff2') format('woff2'); }}
@font-face {{ font-family: 'Questrial'; font-weight: 400; font-display: swap; src: url('app/static/fonts/questrial-latin-400-normal.woff2') format('woff2'); }}


html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button {{
  font-family: 'Poppins', sans-serif;
}}
.stApp {{ background: #FFFFFF; color: {TEKS}; }}
header[data-testid="stHeader"] {{ display: none; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ display: none !important; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 4rem; max-width: 1180px; }}

h1, h2, h3 {{ font-family: 'Questrial', sans-serif !important; font-weight: 400 !important; letter-spacing: -0.2px; }}
.judul-hal {{ font-family: 'Questrial', sans-serif; color: {MERAH}; font-size: 2.6rem; line-height: 1.1; margin: 0.4rem 0 0.2rem; }}
.sub-hal {{ color: {REDUP}; font-size: 0.98rem; max-width: 760px; margin-bottom: 1.4rem; }}
.judul-bagian {{ font-family: 'Questrial', sans-serif; color: {MERAH}; font-size: 1.75rem; margin: 2.2rem 0 0.15rem; }}
.kicker {{ font-size: 0.72rem; font-weight: 600; letter-spacing: 1.6px; text-transform: uppercase; color: {EMAS}; }}
.teks-redup {{ color: {REDUP}; font-size: 0.9rem; }}

/* bar atas */
.bar-atas {{ display: flex; align-items: center; gap: 12px; }}
.bar-atas img {{ height: 40px; }}
.bar-atas .fak {{ line-height: 1.05; }}
.bar-atas .fak b {{ color: {EMAS}; font-size: 0.86rem; font-weight: 600; display: block; }}
.bar-atas .fak span {{ color: {EMAS}; font-size: 0.64rem; }}
div[data-testid="stPageLink"] a {{ border-radius: 999px; padding: 0.3rem 0.95rem; justify-content: center; white-space: nowrap; }}
div[data-testid="stPageLink"] a p {{ font-size: 0.86rem; font-weight: 500; color: {TEKS}; }}
div[data-testid="stPageLink"] a:hover {{ background: #FBEDEE; }}

.garis-atas {{ border: none; border-top: 1px solid {GARIS}; margin: 0.6rem 0 0.4rem; }}

/* hero */
.hero {{ position: relative; overflow: hidden; border-radius: 26px; background: {GRADIEN};
  color: #FFFFFF; padding: 2.4rem 2.6rem 2.2rem; min-height: 330px; }}
.hero .logo {{ display: flex; align-items: center; gap: 10px; margin-bottom: 1.6rem; }}
.hero .logo img {{ height: 46px; }}
.hero .logo b {{ display:block; font-size: 0.92rem; font-weight: 600; }}
.hero .logo span {{ font-size: 0.68rem; opacity: 0.9; }}
.hero h1 {{ font-family: 'Questrial', sans-serif; font-size: 2.15rem; line-height: 1.18; max-width: 620px;
  margin: 0 0 1.3rem; color: #FFFFFF; position: relative; z-index: 2; }}
.hero .nama {{ font-weight: 600; font-size: 0.95rem; position: relative; z-index: 2; }}
.hero .pemb {{ font-size: 0.9rem; opacity: 0.95; position: relative; z-index: 2; }}
.hero .pill {{ display: inline-flex; align-items: center; gap: 8px; margin-top: 1.1rem; border: 1.5px solid rgba(255,255,255,0.9);
  border-radius: 999px; padding: 0.35rem 0.95rem; font-size: 0.82rem; position: relative; z-index: 2; }}
.hero svg.garis-harga {{ position: absolute; right: -10px; bottom: 0; width: 56%; height: 78%; z-index: 1; opacity: 0.9; }}

/* kartu */
.kartu-grad {{ background: {GRADIEN}; color: #FFFFFF; border-radius: 22px; padding: 1.3rem 1.4rem; min-height: 150px; }}
.kartu-grad .angka {{ font-family: 'Questrial', sans-serif; font-size: 2.5rem; line-height: 1; }}
.kartu-grad .ket {{ font-size: 0.8rem; margin-top: 0.45rem; opacity: 0.95; }}
.kartu-putih {{ border: 1px solid {GARIS}; border-radius: 22px; padding: 1.3rem 1.4rem; min-height: 138px; background: #FFFFFF; }}
.kartu-putih .angka {{ font-family: 'Questrial', sans-serif; font-size: 2.2rem; line-height: 1; color: {MERAH}; }}
.kartu-putih .ket {{ font-size: 0.8rem; color: {REDUP}; margin-top: 0.45rem; }}

.kartu-rm {{ background: {GRADIEN}; color: #FFFFFF; border-radius: 22px; padding: 1.3rem 1.3rem 1.4rem; min-height: 232px; }}
.kartu-rm .kode {{ font-family: 'Poppins'; font-weight: 700; font-size: 1.55rem; }}
.kartu-rm .topik {{ font-weight: 600; font-size: 0.95rem; margin: 0.15rem 0 0.7rem; }}
.kartu-rm .tanya {{ font-size: 0.8rem; line-height: 1.45; opacity: 0.95; }}

.pil {{ display: flex; align-items: center; gap: 14px; background: {GRADIEN}; color: #FFFFFF;
  border-radius: 999px; padding: 0.55rem 1.3rem 0.55rem 0.55rem; }}
.pil .bulat {{ flex: 0 0 auto; width: 42px; height: 42px; border-radius: 50%; background: #FFFFFF; color: {MERAH};
  display: flex; align-items: center; justify-content: center; }}
.pil b {{ display: block; font-size: 0.95rem; font-weight: 600; margin-bottom: 2px; }}
.pil span {{ display: block; font-size: 0.74rem; line-height: 1.3; opacity: 0.95; }}

.alur {{ position: relative; background: {GRADIEN}; color: #FFFFFF; border-radius: 20px; padding: 1rem 1.1rem 1.1rem; min-height: 150px; }}
.alur .no {{ font-weight: 600; font-size: 0.95rem; opacity: 0.95; }}
.alur b {{ display: block; font-size: 1.15rem; font-weight: 600; margin: 0.9rem 0 0.25rem; }}
.alur span {{ display: block; font-size: 0.78rem; line-height: 1.4; opacity: 0.95; }}
.alur .ik {{ position: absolute; top: 0.85rem; right: 0.9rem; width: 34px; height: 34px; border-radius: 50%;
  background: rgba(255,255,255,0.95); color: {MERAH}; display: flex; align-items: center; justify-content: center; }}
.catatan {{ border: 1.5px solid {TEKS}; border-radius: 999px; padding: 0.55rem 1.2rem; font-size: 0.85rem;
  font-weight: 500; text-align: center; margin: 1.2rem 0; }}
.temuan {{ border-left: none; background: #FDF4F2; border-radius: 18px; padding: 1rem 1.25rem; font-size: 0.9rem; line-height: 1.6; }}
.temuan b {{ color: {WINE}; }}

.tabel-garis {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; border: none !important; }}
.tabel-garis tr, .tabel-garis th, .tabel-garis td {{ border-left: none !important; border-right: none !important; border-top: none !important; background: transparent !important; }}
.tabel-garis th {{ text-align: left; font-weight: 600; color: {TEKS}; padding: 0.55rem 0.4rem; border-bottom: 1.5px solid {TEKS}; }}
.tabel-garis td {{ padding: 0.5rem 0.4rem; border-bottom: 1px solid {GARIS}; }}
.tabel-garis td.num, .tabel-garis th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}

.label-chip {{ display: inline-block; border-radius: 999px; padding: 0.1rem 0.6rem; font-size: 0.75rem; font-weight: 600; color: #FFFFFF; }}

/* widget */
div[data-baseweb="select"] > div, .stTextArea textarea, .stTextInput input, .stDateInput input {{ border-radius: 12px !important; }}
.stButton > button {{ justify-content: flex-start; text-align: left; border-radius: 999px; border: 1.5px solid {MERAH}; color: {MERAH}; font-weight: 500; }}
.stButton > button[kind="secondary"] > div {{ width: 100%; justify-content: flex-start; }}
.stButton > button[kind="secondary"] p {{ text-align: left; }}
.stButton > button:hover {{ background: #FBEDEE; color: {WINE}; border-color: {WINE}; }}
.stButton > button[kind="primary"] {{ background: {GRADIEN}; color: #FFFFFF; border: none; justify-content: center; padding: 0.4rem 1.6rem; }}
div[data-testid="stTabs"] button p {{ font-size: 0.92rem; font-weight: 500; }}
div[data-testid="stTabs"] [aria-selected="true"] p {{ color: {MERAH}; }}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background: {MERAH}; }}
.kaki {{ color: {REDUP}; font-size: 0.78rem; border-top: 1px solid {GARIS}; margin-top: 3rem; padding-top: 1rem; }}
</style>
"""


def pasang_gaya():
    st.markdown(CSS, unsafe_allow_html=True)
    templat = go.layout.Template()
    templat.layout = go.Layout(
        font=dict(family="Poppins, sans-serif", size=12, color=TEKS),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        xaxis=dict(showgrid=False, hoverformat="%d/%m/%Y", linecolor="#BDBDBD", ticks="outside", tickcolor="#BDBDBD", zeroline=False),
        yaxis=dict(gridcolor="#F0EDED", zeroline=False, linecolor="#FFFFFF"),
        hoverlabel=dict(font=dict(family="Poppins, sans-serif", size=12), bgcolor="#FFFFFF", bordercolor="#DDDDDD"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=30, b=10),
        separators=",.",
        colorway=list(WARNA_SKENARIO.values()),
    )
    pio.templates["ta"] = templat
    pio.templates.default = "ta"


def bar_atas(halaman, aktif):
    kiri, kanan = st.columns([1.1, 3.4], vertical_alignment="center")
    with kiri:
        st.markdown(
            f'<div class="bar-atas"><img src="data:image/png;base64,{gambar_b64("logo_color.png")}">'
            '<div class="fak"><b>Fakultas Informatika</b><span>School of Computing</span></div></div>',
            unsafe_allow_html=True)
    with kanan:
        with st.container(key="nav"):
            kol = st.columns([len(h.title) + 6 for h in halaman], gap="small")
            for k, h in zip(kol, halaman):
                k.page_link(h)
    i = next((n for n, h in enumerate(halaman, 1) if h.url_path == aktif.url_path), 1)
    st.markdown(
        f"<style>.st-key-nav [data-testid='stColumn']:nth-child({i}) a {{ background: {GRADIEN}; }}"
        f".st-key-nav [data-testid='stColumn']:nth-child({i}) a p {{ color: #FFFFFF !important; }}</style>",
        unsafe_allow_html=True)
    st.markdown('<hr class="garis-atas">', unsafe_allow_html=True)


def judul_halaman(judul, sub=None, kicker=None):
    html = ""
    if kicker:
        html += f'<div class="kicker">{kicker}</div>'
    html += f'<div class="judul-hal">{judul}</div>'
    if sub:
        html += f'<div class="sub-hal">{sub}</div>'
    st.markdown(html, unsafe_allow_html=True)


def judul_bagian(judul, sub=None, kicker=None):
    html = f'<div class="kicker">{kicker}</div>' if kicker else ""
    html += f'<div class="judul-bagian">{judul}</div>'
    if sub:
        html += f'<div class="sub-hal" style="margin-bottom:0.8rem">{sub}</div>'
    st.markdown(html, unsafe_allow_html=True)


def kartu(angka, ket, gaya="grad"):
    kelas = "kartu-grad" if gaya == "grad" else "kartu-putih"
    st.markdown(f'<div class="{kelas}"><div class="angka">{angka}</div><div class="ket">{ket}</div></div>',
                unsafe_allow_html=True)


def kartu_rm(kode, topik, tanya):
    st.markdown(f'<div class="kartu-rm"><div class="kode">{kode}</div><div class="topik">{topik}</div>'
                f'<div class="tanya">{tanya}</div></div>', unsafe_allow_html=True)


def pil(nama_ikon, judul, sub):
    st.markdown(f'<div class="pil"><div class="bulat">{ikon(nama_ikon, 20, MERAH)}</div>'
                f'<div><b>{judul}</b><span>{sub}</span></div></div>', unsafe_allow_html=True)


def alur(no, nama_ikon, judul, sub):
    st.markdown(f'<div class="alur"><div class="no">{no:02d}</div><div class="ik">{ikon(nama_ikon, 18, MERAH)}</div>'
                f'<b>{judul}</b><span>{sub}</span></div>', unsafe_allow_html=True)


def catatan(teks):
    st.markdown(f'<div class="catatan">{teks}</div>', unsafe_allow_html=True)


def temuan(html):
    st.markdown(f'<div class="temuan">{html}</div>', unsafe_allow_html=True)


def chip(label):
    return f'<span class="label-chip" style="background:{WARNA_LABEL.get(label, REDUP)}">{label}</span>'


def tabel_html(df, kolom_angka=(), kolom_html=()):
    kepala = "".join(f'<th class="{"num" if c in kolom_angka else ""}">{c}</th>' for c in df.columns)
    baris = []
    for _, r in df.iterrows():
        sel = "".join(f'<td class="{"num" if c in kolom_angka else ""}">{r[c]}</td>' for c in df.columns)
        baris.append(f"<tr>{sel}</tr>")
    st.markdown(f'<table class="tabel-garis"><thead><tr>{kepala}</tr></thead><tbody>{"".join(baris)}</tbody></table>',
                unsafe_allow_html=True)


def angka_id(x, des=1):
    """Format angka Indonesia: 1.234,5"""
    s = f"{x:,.{des}f}"
    return s.replace(",", "#").replace(".", ",").replace("#", ".")


def kaki():
    st.markdown(
        '<div class="kaki">Prototype tugas akhir S1 Sains Data, Fakultas Informatika, Telkom University. '
        'Semua angka diambil dari hasil penelitian (data 4 Jan 2021 – 30 Des 2025) tanpa melatih ulang model. '
        'Bukan rekomendasi investasi.</div>', unsafe_allow_html=True)
