"""
Prototype TA: Prediksi Harga Saham Blue-Chip Indonesia menggunakan Model LSTM
dengan Integrasi Sentimen Berita Keuangan Berbasis IndoBERT.

Jalankan:  streamlit run app.py
"""
import streamlit as st

import ui

st.set_page_config(page_title="Prototype TA · Rifa Mayshakori", page_icon="assets/logo_color.png",
                   layout="wide", initial_sidebar_state="collapsed")
ui.pasang_gaya()

HALAMAN = [
    st.Page("views/beranda.py", title="Beranda", default=True),
    st.Page("views/berita.py", title="Berita & Sentimen", url_path="berita"),
    st.Page("views/indobert.py", title="Coba IndoBERT", url_path="indobert"),
    st.Page("views/analisis.py", title="Berita & Harga", url_path="berita-harga"),
    st.Page("views/prediksi.py", title="Prediksi LSTM", url_path="prediksi"),
]

halaman = st.navigation(HALAMAN, position="hidden")
ui.bar_atas(HALAMAN, halaman)
halaman.run()
ui.kaki()
