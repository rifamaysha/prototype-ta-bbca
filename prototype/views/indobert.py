import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import ui

# Pengaturan inferensi sama dengan kode_ta/01_label_sentimen.py
MAX_LENGTH, STRIDE, MAX_CHUNKS = 512, 128, 4
NAMA_LABEL = {"positive": "Positif", "neutral": "Netral", "negative": "Negatif"}
FOLDER_LOKAL = Path(__file__).resolve().parents[2] / "indobert_bbca_sentiment"


def sumber_model():
    """Urutan: secrets MODEL_ID -> variabel lingkungan MODEL_ID -> folder lokal indobert_bbca_sentiment/."""
    try:
        mid = st.secrets.get("MODEL_ID")
    except Exception:
        mid = None
    mid = mid or os.environ.get("MODEL_ID")
    if mid:
        return mid
    return str(FOLDER_LOKAL) if (FOLDER_LOKAL / "config.json").exists() else None


def _token():
    try:
        return st.secrets.get("HF_TOKEN")
    except Exception:
        return None


def lokasi_model(sumber, token=None):
    """Cari folder yang berisi config.json di repo Hugging Face (bisa di akar repo atau di subfolder).

    Mengembalikan subfolder ("" bila di akar). Gagal dengan pesan jelas bila file model tidak lengkap.
    """
    if Path(sumber).exists():
        return ""
    from huggingface_hub import list_repo_files

    berkas = list_repo_files(sumber, token=token)
    konfig = [f for f in berkas if f.endswith("config.json") and not f.endswith("tokenizer_config.json")]
    if not konfig:
        raise RuntimeError(f"config.json tidak ditemukan di {sumber}. File yang ada: {', '.join(berkas)}")
    sub = str(Path(konfig[0]).parent) if "/" in konfig[0] else ""
    awal = f"{sub}/" if sub else ""
    perlu_model = any(f in berkas for f in (awal + "model.safetensors", awal + "pytorch_model.bin"))
    perlu_tok = any(f in berkas for f in (awal + "tokenizer.json", awal + "vocab.txt"))
    if not (perlu_model and perlu_tok):
        raise RuntimeError("File model belum lengkap (butuh model.safetensors/pytorch_model.bin dan "
                           f"tokenizer.json/vocab.txt dalam folder yang sama). File yang ada: {', '.join(berkas)}")
    return sub


@st.cache_resource(show_spinner="Memuat IndoBERT (sekali saja)...")
def muat_model(sumber):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    token = _token()
    sub = lokasi_model(sumber, token)
    kw = {"token": token, **({"subfolder": sub} if sub else {})}
    tok = AutoTokenizer.from_pretrained(sumber, **kw)
    if len(tok) < 1000:  # tokenizer tanpa vocab akan memetakan semua kata ke [UNK]
        raise RuntimeError("Tokenizer termuat tanpa kosakata; pastikan vocab.txt atau tokenizer.json ikut diunggah.")
    model = AutoModelForSequenceClassification.from_pretrained(sumber, **kw).eval()
    torch.set_num_threads(2)
    return tok, model


def klasifikasi(teks, tok, model):
    import torch

    teks = re.sub(r"\s+", " ", teks).strip()
    enc = tok([teks], max_length=MAX_LENGTH, stride=STRIDE, truncation=True, padding="longest",
              return_overflowing_tokens=True, return_tensors="pt")
    enc.pop("overflow_to_sample_mapping", None)
    masukan = {k: v[:MAX_CHUNKS] for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
    with torch.no_grad():
        p = torch.softmax(model(**masukan).logits.float(), dim=-1).mean(0).numpy()
    label = [NAMA_LABEL.get(model.config.id2label[i].lower(), model.config.id2label[i]) for i in range(len(p))]
    return dict(zip(label, p)), len(masukan["input_ids"])


ui.judul_halaman(
    "Coba IndoBERT",
    "Model indolem/indobert-base-uncased yang di-fine-tune pada 514 artikel CNBC Indonesia berlabel manual. "
    "Tempel judul atau isi berita tentang BBCA, lalu lihat label dan probabilitasnya.",
    kicker="Klasifikasi sentimen",
)

b = data.berita()
contoh = []
for lab, kol in (("Positif", "p_positif"), ("Netral", "p_netral"), ("Negatif", "p_negatif")):
    c = b[(b["label"] == lab) & (b["hari_bursa"] >= "2025-01-01")].nlargest(1, kol)
    contoh.append(c["judul"].iloc[0])

if "teks_indobert" not in st.session_state:
    st.session_state.teks_indobert = contoh[0]

kiri, kanan = st.columns([1.35, 1], gap="large")
with kiri:
    st.markdown('<div class="teks-redup">Contoh judul dari korpus penelitian:</div>', unsafe_allow_html=True)
    for i, c in enumerate(contoh):
        if st.button(c, key=f"contoh{i}", use_container_width=True):
            st.session_state.teks_indobert = c
    teks = st.text_area("Teks berita", key="teks_indobert", height=170, max_chars=6000)
    jalan = st.button("Klasifikasi", type="primary")

with kanan:
    sumber = sumber_model()
    if sumber is None:
        st.markdown(
            '<div class="temuan"><b>Model belum dihubungkan.</b><br>'
            "Bobot model berukuran ratusan MB sehingga tidak disimpan di GitHub. Unggah folder <code>indobert_bbca_sentiment</code> "
            "ke Hugging Face Hub, lalu isi <code>MODEL_ID</code> di <i>Secrets</i> Streamlit. "
            "Saat dijalankan di komputer sendiri, folder itu cukup diletakkan sejajar dengan folder "
            "<code>prototype</code>.</div>", unsafe_allow_html=True)
    elif jalan and teks.strip():
        try:
            tok, model = muat_model(sumber)
            proba, n_potong = klasifikasi(teks, tok, model)
        except Exception as e:  # koneksi, token, atau memori
            st.error(f"Model gagal dimuat atau dijalankan: {e}")
            st.stop()
        lab = max(proba, key=proba.get)
        skor = proba.get("Positif", 0) - proba.get("Negatif", 0)
        st.markdown(
            f'<div class="kartu-grad"><div class="ket" style="margin:0 0 .3rem">Label</div>'
            f'<div class="angka">{lab}</div><div class="ket">skor p(positif) − p(negatif) = '
            f'{ui.angka_id(skor, 3)} · {n_potong} potongan teks</div></div>', unsafe_allow_html=True)
        urut = ["Positif", "Netral", "Negatif"]
        fig = go.Figure(go.Bar(
            x=[proba.get(k, 0) for k in urut], y=urut, orientation="h",
            marker_color=[ui.WARNA_LABEL[k] for k in urut],
            text=[f"{100 * proba.get(k, 0):.1f}%".replace(".", ",") for k in urut], textposition="outside",
            hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_layout(height=200, xaxis=dict(range=[0, 1.12], tickformat=".0%", showgrid=True,
                                                 gridcolor="#F0EDED"),
                          yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.markdown('<div class="temuan">Hasil klasifikasi muncul di sini setelah tombol <b>Klasifikasi</b> ditekan. '
                    "Pemuatan pertama memerlukan beberapa detik.</div>", unsafe_allow_html=True)

st.write("")
ui.judul_bagian("Seberapa akurat skornya?",
                "Skor dipakai sebagai masukan semua analisis, jadi kualitasnya diperiksa lebih dulu (Pengujian 1).")
v = data.baca("validasi_bisnis_kontan")
bk = v[(v["cakupan"] == "tanpa_kurs") & (v["sumber"] == "bisnis+kontan")].iloc[0]
k1, k2, k3 = st.columns(3)
with k1:
    ui.kartu("73,2%", "akurasi out-of-fold pada 514 artikel CNBC (5-fold), macro-F1 0,726")
with k2:
    ui.kartu(f"{ui.angka_id(100 * bk['akurasi_sampel'])}%",
             f"akurasi pada {int(bk['n'])} artikel Bisnis.com dan Kontan berlabel manual (tanpa kurs)", "putih")
with k3:
    ui.kartu(ui.angka_id(bk["cohen_kappa"], 3), "Cohen's κ pada sampel Bisnis.com dan Kontan yang sama", "putih")

st.write("")
cm = data.baca("validasi_confusion_matrix", index_col=0)
urut = ["Negative", "Neutral", "Positive"]
nama = [NAMA_LABEL[u.lower()] for u in urut]
z = cm.loc[[f"manual_{u}" for u in urut], [f"pred_{u}" for u in urut]].to_numpy()
fig = go.Figure(go.Heatmap(
    z=z, x=nama, y=nama, text=z, texttemplate="%{text}", textfont=dict(size=15),
    colorscale=[[0, "#FFFFFF"], [0.5, "#F6B59A"], [1, ui.MERAH]], showscale=False,
    hovertemplate="manual %{y}, prediksi %{x}: %{z} artikel<extra></extra>"))
fig.update_layout(height=330, width=420, xaxis=dict(title="Prediksi IndoBERT", side="top"),
                  yaxis=dict(title="Label manual", autorange="reversed"), margin=dict(l=10, r=10, t=60, b=10))
c1, c2 = st.columns([1, 1.2], gap="large")
with c1:
    st.plotly_chart(fig, use_container_width=False, config={"displayModeBar": False})
with c2:
    ui.temuan(
        "Matriks kebingungan pada 79 artikel Bisnis.com dan Kontan (tanpa artikel kurs). "
        "Kesalahan terbanyak adalah artikel <b>positif yang diprediksi netral</b> (10 artikel) dan "
        "<b>netral yang diprediksi positif</b> (7 artikel); kelas negatif memiliki recall tertinggi. "
        "Akurasi pada kedua media ini lebih rendah daripada CNBC Indonesia, sehingga skornya lebih berderau.")
