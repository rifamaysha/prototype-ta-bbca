"""Pemuat data (semua file di folder data/ dibuat oleh siapkan_data.py)."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"


@st.cache_data
def baca(nama, **kw):
    return pd.read_csv(DATA / f"{nama}.csv", **kw)


@st.cache_data
def meta():
    return json.loads((DATA / "meta.json").read_text())


@st.cache_data
def berita():
    b = baca("berita", parse_dates=["hari_bursa"])
    b["waktu_terbit"] = pd.to_datetime(b["waktu_terbit"])
    return b


@st.cache_data
def harian():
    return baca("harian", parse_dates=["tanggal"])


@st.cache_data
def prediksi():
    return baca("prediksi_uji", parse_dates=["tanggal", "tanggal_asal"])
