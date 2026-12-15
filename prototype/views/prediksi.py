import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data
import ui

SK = ["S1", "S2", "S3", "S4"]
FOLD = {1: "Jul–Des 2022", 2: "Jan–Jun 2023", 3: "Jul–Des 2023", 4: "Jan–Jun 2024", 5: "Jul–Des 2024", 6: "Jan–Jun 2025"}

ui.judul_halaman(
    "Prediksi LSTM",
    "Empat skenario LSTM memprediksi harga penutupan BBCA lima hari bursa ke depan (t+5) dan dibandingkan dengan "
    "random walk, yaitu harga hari ini dipakai sebagai prediksi lima hari lagi.",
    kicker="Tahap 2 · RM3 dan RM4",
)

# Desain faktorial
c1, c2 = st.columns([1, 1.25], gap="large")
with c1:
    st.markdown(
        f"""
<table class="tabel-garis" style="text-align:center">
<thead><tr><th></th><th style="text-align:center">tanpa IHSG</th><th style="text-align:center">dengan IHSG</th></tr></thead>
<tbody>
<tr><td style="text-align:left"><b>tanpa sentimen</b></td><td><b style="color:{ui.WARNA_SKENARIO['S1']}">S1</b></td>
<td><b style="color:{ui.WARNA_SKENARIO['S3']}">S3</b></td></tr>
<tr><td style="text-align:left"><b>dengan sentimen</b></td><td><b style="color:{ui.WARNA_SKENARIO['S2']}">S2</b></td>
<td><b style="color:{ui.WARNA_SKENARIO['S4']}">S4</b></td></tr>
</tbody></table>""", unsafe_allow_html=True)
with c2:
    st.markdown(
        '<div class="teks-redup">Semua skenario memakai 12 fitur harga dan musiman. Sentimen = <code>S_decay</code> + '
        '<code>has_news</code>; IHSG = <code>ret_ihsg</code> + <code>ret_ihsg_roll5</code>. LSTM 128–64, dropout 0,2, '
        'lookback 30 hari, Adam 0,001, batch 32, early stopping 10; target return 5 hari yang dikembalikan ke harga; '
        'ensemble tiga seed (42, 123, 2024).</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Uji akhir Jul–Des 2025", "Walk-forward validation", "Uji Diebold–Mariano",
                                  "RM4 · Error per hari"])

# ------------------------------------------------------------------ uji akhir
with tab1:
    p = data.prediksi()
    mode = st.segmented_control("Tampilan", ["Rentang S1–S4", "Per skenario"], default="Rentang S1–S4")
    pilih = SK
    if mode == "Per skenario":
        pilih = st.multiselect("Skenario", SK, default=["S1", "S2"], format_func=ui.NAMA_SKENARIO.get) or ["S1"]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.66, 0.34], vertical_spacing=0.07)
    hov = "%{x|%d/%m/%Y}<br>%{fullData.name}: Rp%{y:,.0f}<extra></extra>"
    if mode == "Per skenario":
        for s in pilih:
            fig.add_trace(go.Scatter(x=p["tanggal"], y=p[s], name=ui.NAMA_SKENARIO[s], mode="lines",
                                     line=dict(color=ui.WARNA_SKENARIO[s], width=1.6), hovertemplate=hov), row=1, col=1)
    else:
        lo, hi = p[SK].min(axis=1), p[SK].max(axis=1)
        fig.add_trace(go.Scatter(x=p["tanggal"], y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=p["tanggal"], y=lo, fill="tonexty", fillcolor="rgba(215,38,61,0.18)", line=dict(width=0),
                                 name="rentang S1–S4", hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=p["tanggal"], y=p[SK].mean(axis=1), name="rata-rata S1–S4", mode="lines",
                                 line=dict(color=ui.MERAH, width=1.6), hovertemplate=hov), row=1, col=1)
    fig.add_trace(go.Scatter(x=p["tanggal"], y=p["RW"], name="Random walk", mode="lines",
                             line=dict(color=ui.WARNA_SKENARIO["RW"], width=1.4, dash="dot"), hovertemplate=hov), row=1, col=1)
    fig.add_trace(go.Scatter(x=p["tanggal"], y=p["y_true"], name="Harga aktual", mode="lines",
                             line=dict(color=ui.WARNA_AKTUAL, width=2), hovertemplate=hov), row=1, col=1)
    for s in pilih + ["RW"]:
        fig.add_trace(go.Scatter(x=p["tanggal"], y=(p[s] - p["y_true"]).abs().cumsum(), mode="lines",
                                 name=f"akumulasi |error| {s}", showlegend=False,
                                 line=dict(color=ui.WARNA_SKENARIO[s], width=1.4, dash="dot" if s == "RW" else "solid"),
                                 hovertemplate="%{x|%d/%m/%Y}<br>" + s + ": Rp%{y:,.0f}<extra></extra>"), row=2, col=1)
    fig.update_yaxes(title_text="Rp", tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(title_text="akumulasi |error|", tickformat=",.0f", row=2, col=1)
    fig.update_xaxes(title_text="tanggal target (t+5)", row=2, col=1)
    fig.update_xaxes(tickformat="%m/%Y")
    fig.update_layout(height=560, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    m = data.baca("metrik_uji")
    piv = m.pivot(index="skenario", columns="metric", values="ensemble").loc[SK + ["RW"]]
    sd = m[m["metric"] == "MAE"].set_index("skenario")["std_seed"]
    tb = pd.DataFrame({
        "Skenario": [ui.NAMA_SKENARIO[s] for s in piv.index],
        "MAE (Rp)": piv["MAE"].map(lambda v: ui.angka_id(v, 1)),
        "SD seed": [ui.angka_id(sd[s], 1) if s != "RW" else "–" for s in piv.index],
        "RMSE (Rp)": piv["RMSE"].map(lambda v: ui.angka_id(v, 1)),
        "MAPE": piv["MAPE"].map(lambda v: ui.angka_id(v, 2) + "%"),
        "Total |error| (Rp)": piv["TAE"].map(lambda v: ui.angka_id(v, 0)),
        "Bias (Rp)": piv["Bias"].map(lambda v: ui.angka_id(v, 1)),
    })
    ui.judul_bagian("Metrik uji akhir", "127 prediksi, ensemble tiga seed.")
    ui.tabel_html(tb, kolom_angka=tuple(tb.columns[1:]))
    mae = piv["MAE"]
    st.write("")
    ui.temuan(
        f"Keempat skenario menghasilkan MAE Rp{ui.angka_id(mae[SK].min())}–{ui.angka_id(mae[SK].max())}, sedangkan "
        f"random walk Rp{ui.angka_id(mae['RW'])}. Selisih antar-skenario paling besar Rp{ui.angka_id(mae[SK].max() - mae[SK].min())}, "
        f"lebih kecil daripada simpangan baku MAE antar-seed (Rp{ui.angka_id(sd[SK].min())}–{ui.angka_id(sd[SK].max())}).")

# ------------------------------------------------------------------ WFV
with tab2:
    f = data.baca("wfv_fold")
    fig = go.Figure()
    rw = f[f["skenario"] == "RW"].sort_values("fold")
    fig.add_trace(go.Bar(x=[FOLD[i] for i in rw["fold"]], y=rw["MAE"], name="Random walk",
                         marker_color="#E3E3E3", width=0.7, hovertemplate="RW: Rp%{y:,.1f}<extra></extra>"))
    geser = {"S1": -0.24, "S2": -0.08, "S3": 0.08, "S4": 0.24}
    for s in SK:
        d = f[f["skenario"] == s].sort_values("fold")
        fig.add_trace(go.Scatter(x=[FOLD[i] for i in d["fold"]], y=d["MAE"], mode="markers", name=ui.NAMA_SKENARIO[s],
                                 marker=dict(size=11, color=ui.WARNA_SKENARIO[s], line=dict(color="#FFFFFF", width=1.5)),
                                 hovertemplate=s + ": Rp%{y:,.1f}<extra></extra>"))
    fig.update_layout(height=400, yaxis=dict(title="MAE (Rp)"), hovermode="x unified", scattermode="group",
                      scattergap=0.6)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Enam fold, masing-masing diuji pada enam bulan berikutnya; penanda = ensemble tiga seed.")

    w = data.baca("wfv_ringkas").set_index("skenario").loc[SK + ["RW"]]
    tb = pd.DataFrame({
        "Skenario": [ui.NAMA_SKENARIO[s] for s in w.index],
        "MAE rata-rata (Rp)": w["MAE_mean"].map(lambda v: ui.angka_id(v, 1)),
        "RMSE rata-rata (Rp)": w["RMSE_mean"].map(lambda v: ui.angka_id(v, 1)),
        "MAPE": w["MAPE_mean"].map(lambda v: ui.angka_id(v, 2) + "%"),
        "Fold mengungguli RW": [f"{int(v)} dari 6" if not pd.isna(v) else "–" for v in w["fold_kalahkan_RW"]],
    })
    ui.tabel_html(tb, kolom_angka=tuple(tb.columns[1:]))
    st.write("")
    urut = w["MAE_mean"].sort_values()
    ui.temuan("Urutan MAE rata-rata: " + ", ".join(
        f"{'random walk' if s == 'RW' else s} (Rp{ui.angka_id(v)})" for s, v in urut.items())
        + ". Setiap skenario hanya mengungguli random walk pada satu dari enam fold, yaitu Jul–Des 2022.")

# ------------------------------------------------------------------ DM
with tab3:
    dm = data.baca("dm")
    NAMA_DATA = {"uji Jul-Des 2025": "Uji akhir Jul–Des 2025", "WFV 6 fold gabungan": "WFV, gabungan 6 fold"}
    pilihan = st.segmented_control("Data", list(dm["data"].unique()), default=dm["data"].iloc[0],
                                   format_func=lambda v: NAMA_DATA.get(v, v))
    pilihan = pilihan or dm["data"].iloc[0]
    d = dm[dm["data"] == pilihan]
    tb = pd.DataFrame({
        "Perbandingan": d["perbandingan"].str.replace(r"^(S\d) vs RW \(.*\)$", r"\1 vs random walk", regex=True),
        "DM": d["DM"].map(lambda v: ui.angka_id(v, 3)),
        "p": d["p_value"].map(lambda v: ui.angka_id(v, 4)),
        "Kesimpulan": d["kesimpulan"].str.capitalize(),
    })
    ui.tabel_html(tb, kolom_angka=("DM", "p"))
    st.caption(f"Koreksi Harvey–Leybourne–Newbold, varians jangka panjang hingga lag 4; T = {int(d['T'].iloc[0])} prediksi. "
               "DM positif berarti model pertama memiliki error lebih besar. α = 0,05.")

# ------------------------------------------------------------------ RM4
with tab4:
    e = data.baca("error_hari_berita")
    fig = go.Figure()
    for kel, warna in (("ada berita", ui.MERAH), ("tanpa berita", "#9E9E9E")):
        d = e[e["kelompok"] == kel].set_index("skenario").loc[SK]
        n = int(d["n"].iloc[0])
        fig.add_trace(go.Scatter(x=[ui.NAMA_SKENARIO[s] for s in SK], y=d["rMAE"], name=f"hari asal {kel} (n = {n})",
                                 mode="markers+text", marker=dict(size=15, color=warna, line=dict(color="#FFFFFF", width=1.5)),
                                 text=[ui.angka_id(v, 3) for v in d["rMAE"]], textposition="middle right",
                                 textfont=dict(size=11, color=ui.REDUP),
                                 hovertemplate="%{x}<br>rMAE %{y:.3f}<extra></extra>"))
    fig.add_hline(y=1, line_dash="dot", line_color=ui.REDUP,
                  annotation_text="random walk = 1", annotation_position="top left",
                  annotation_font=dict(size=11, color=ui.REDUP))
    fig.update_layout(height=380, scattermode="group", scattergap=0.75,
                      yaxis=dict(title="rMAE (MAE model / MAE random walk)", range=[0.95, 1.07]))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    d = e.set_index(["skenario", "kelompok"])
    ui.temuan(
        f"Dari 715 prediksi walk-forward validation, seluruh skenario memiliki rMAE "
        f"{ui.angka_id(d.xs('ada berita', level=1)['rMAE'].min(), 3)}–{ui.angka_id(d.xs('ada berita', level=1)['rMAE'].max(), 3)} "
        f"pada hari asal yang berberita dan {ui.angka_id(d.xs('tanpa berita', level=1)['rMAE'].min(), 3)}–"
        f"{ui.angka_id(d.xs('tanpa berita', level=1)['rMAE'].max(), 3)} pada hari tanpa berita. "
        "Nilai di atas 1 berarti error model lebih besar daripada random walk.")
