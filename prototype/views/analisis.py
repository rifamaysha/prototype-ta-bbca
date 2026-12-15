import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import ui

ui.judul_halaman(
    "Berita & Harga",
    "Analisis statistik tanpa model prediksi: kapan sentimen berita berkaitan dengan return BBCA (RM1), "
    "dan apakah hari berberita bergerak berbeda dari hari tanpa berita (RM2).",
    kicker="Tahap 1 · RM1 dan RM2",
)

tab1, tab2 = st.tabs(["RM1 · Waktu hubungan", "RM2 · Hari berberita"])

# ------------------------------------------------------------------ RM1
with tab1:
    lag = data.baca("rq1_korelasi_lag")
    SERI = {"gabungan": "Gabungan tiga media", "cnbc": "CNBC Indonesia", "bisnis": "Bisnis.com",
            "kontan": "Kontan", "laporan pasar": "Laporan pasar", "bukan laporan pasar": "Bukan laporan pasar"}
    pilih = st.segmented_control("Seri berita", list(SERI), default="gabungan", format_func=SERI.get)
    pilih = pilih or "gabungan"
    d = lag[lag["seri"] == pilih].sort_values("lag")
    z = np.arctanh(d["pearson"].clip(-0.999, 0.999))
    se = 1 / np.sqrt(d["n"] - 3)
    bawah, atas = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    sig = d["q_BH"] < 0.05

    fig = go.Figure()
    fig.add_vrect(x0=-2.5, x1=-0.5, fillcolor="#F3F1F1", line_width=0, layer="below")
    fig.add_annotation(x=-1.5, y=1, yref="paper", text="return sebelum berita", showarrow=False,
                       font=dict(size=11, color=ui.REDUP), yanchor="top")
    fig.add_annotation(x=1.5, y=1, yref="paper", text="return sesudah berita", showarrow=False,
                       font=dict(size=11, color=ui.REDUP), yanchor="top")
    fig.add_hline(y=0, line_color="#BDBDBD", line_width=1)
    fig.add_trace(go.Scatter(
        x=d["lag"], y=d["pearson"], mode="markers",
        error_y=dict(type="data", symmetric=False, array=atas - d["pearson"], arrayminus=d["pearson"] - bawah,
                     color=ui.MERAH, thickness=1.5, width=0),
        marker=dict(size=13, color=np.where(sig, ui.MERAH, "#FFFFFF"), line=dict(color=ui.MERAH, width=2)),
        customdata=np.c_[d["n"], d["p_pearson"], d["q_BH"]],
        hovertemplate="lag %{x}<br>r = %{y:.3f}<br>n = %{customdata[0]}<br>p = %{customdata[1]:.4f}"
                      "<br>q (BH) = %{customdata[2]:.4f}<extra></extra>", showlegend=False))
    fig.update_layout(height=380, xaxis=dict(title="lag (hari bursa) terhadap hari informasi τ", dtick=1),
                      yaxis=dict(title="korelasi Pearson", range=[-0.3, 0.55]))
    c1, c2 = st.columns([1.6, 1], gap="large")
    with c1:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("Data latih (s.d. Juni 2025), hari berberita. Garis: interval kepercayaan 95%. "
                   "Penanda berisi: signifikan setelah koreksi Benjamini–Hochberg (q < 0,05).")
    with c2:
        g = lag[lag["seri"] == "gabungan"].set_index("lag")
        ui.temuan(
            f"Pada seri gabungan, korelasi signifikan hanya pada <b>lag −1</b> (r = {ui.angka_id(g.loc[-1, 'pearson'], 3)}) "
            f"dan <b>lag 0</b> (r = {ui.angka_id(g.loc[0, 'pearson'], 3)}). "
            "Pada lag 1 sampai 3 tidak ada korelasi yang signifikan.<br><br>"
            "Signifikannya lag −1 mengindikasikan bahwa sebagian berita <b>mengikuti</b> pergerakan harga. "
            "Korelasi ini tidak ditafsirkan sebagai sebab-akibat.")

    ui.judul_bagian("Menurut jam terbit", "Korelasi skor sentimen dengan return di sekitar hari informasi, "
                    "dikelompokkan menurut jendela waktu publikasi berita (data latih).")
    jam = data.baca("rq1_korelasi_jam_terbit")
    URUT_J = ["pra-buka 00-09", "sesi 1 09-12", "sesi 2 12-16", "malam 16-24", "akhir pekan", "libur bursa"]
    URUT_T = ["r hari sebelum tau", "gap hari tau", "intraday hari tau", "r hari tau", "r hari tau+1"]
    NAMA_T = ["return hari<br>sebelum τ", "gap pembukaan<br>hari τ", "intraday<br>hari τ", "return<br>hari τ",
              "return<br>hari τ+1"]
    piv = jam.pivot(index="jendela", columns="target", values="pearson").loc[URUT_J, URUT_T]
    pv = jam.pivot(index="jendela", columns="target", values="p_pearson").loc[URUT_J, URUT_T]
    nn = jam.drop_duplicates("jendela").set_index("jendela").loc[URUT_J]
    teks = [[f"{v:.2f}".replace(".", ",") + ("*" if p < 0.05 else "") for v, p in zip(rv, rp)]
            for rv, rp in zip(piv.to_numpy(), pv.to_numpy())]
    label_j = [f"{j}  (n={int(nn.loc[j, 'n'])})" for j in URUT_J]
    fig = go.Figure(go.Heatmap(
        z=piv.to_numpy(), x=NAMA_T, y=label_j, text=teks, texttemplate="%{text}", textfont=dict(size=12),
        zmid=0, zmin=-0.4, zmax=0.4, colorscale=[[0, "#3B6E8F"], [0.5, "#F4F4F4"], [1, ui.MERAH]],
        colorbar=dict(title="r", thickness=10, len=0.8),
        hovertemplate="%{y}<br>%{x}<br>r = %{z:.3f}<extra></extra>"))
    fig.update_layout(height=360, xaxis=dict(side="top"), yaxis=dict(autorange="reversed"),
                      margin=dict(l=10, r=10, t=70, b=10))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Tanda \\* = p < 0,05 (tanpa koreksi). n = jumlah hari informasi pada jendela tersebut.")
    ui.temuan("Berita <b>malam</b> berkorelasi 0,34 dengan sesi yang baru ditutup, tetapi hampir nol dengan sesi "
              "berikutnya. Berita <b>pra-buka</b> dan <b>akhir pekan</b> juga tidak berkorelasi dengan sesi berikutnya. "
              "Berita <b>sesi 1</b> berkorelasi dengan gap pembukaan, yaitu pergerakan sebelum berita terbit, dan "
              "berita <b>sesi 2</b> paling kuat berkorelasi dengan return hari yang sama. "
              "Jendela libur bursa hanya mencakup 30 hari.")

# ------------------------------------------------------------------ RM2
with tab2:
    bvt = data.baca("rq2_berita_vs_tanpa").set_index("ukuran")
    hari_b, hari_t = int(bvt.loc["jumlah hari", "hari berita"]), int(bvt.loc["jumlah hari", "hari tanpa berita"])
    k1, k2, k3 = st.columns(3)
    with k1:
        ui.kartu(f"{ui.angka_id(hari_b, 0)} vs {hari_t}", "hari dengan berita vs hari tanpa berita (4 Jan 2021 – 30 Des 2025)")
    with k2:
        ui.kartu(f"{ui.angka_id(bvt.loc['rata-rata |return| %', 'hari berita'], 2)}%",
                 f"rata-rata return absolut hari berita, vs {ui.angka_id(bvt.loc['rata-rata |return| %', 'hari tanpa berita'], 2)}% "
                 f"tanpa berita (p = {ui.angka_id(bvt.loc['rata-rata |return| %', 'p'], 3)})", "putih")
    with k3:
        ui.kartu(f"p = {ui.angka_id(bvt.loc['rata-rata return %', 'p'], 2)}",
                 "rata-rata return kedua kelompok tidak berbeda; median keduanya nol", "putih")

    ui.judul_bagian("Perbandingan hari dengan dan tanpa berita")
    tb = bvt.drop(index="jumlah hari").reset_index()
    tb["hari berita"] = tb["hari berita"].map(lambda v: "–" if pd.isna(v) else ui.angka_id(v, 4))
    tb["hari tanpa berita"] = tb["hari tanpa berita"].map(lambda v: "–" if pd.isna(v) else ui.angka_id(v, 4))
    tb["p"] = tb["p"].map(lambda v: ui.angka_id(v, 4))
    tb.columns = ["Ukuran", "Hari berita", "Hari tanpa berita", "p", "Uji"]
    ui.tabel_html(tb, kolom_angka=("Hari berita", "Hari tanpa berita", "p"))

    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        ui.judul_bagian("Return menurut kelas sentimen", "Rata-rata return harian menurut label dominan hari itu, "
                        "dengan interval kepercayaan 95%.")
        rk = data.baca("rq2_return_per_kelas")
        nama = {"Positive": "Positif", "Neutral": "Netral", "Negative": "Negatif", "Tanpa berita": "Tanpa berita"}
        rk["nama"] = rk["kelas"].map(nama)
        warna = [ui.WARNA_LABEL.get(n, "#D9D9D9") for n in rk["nama"]]
        fig = go.Figure(go.Bar(
            x=[f"{a}<br><span style='font-size:11px'>{n} hari</span>" for a, n in zip(rk["nama"], rk["n"])],
            y=rk["rata2_return_%"], marker_color=warna, width=0.55,
            error_y=dict(type="data", array=rk["ik95_%"], color="#555555", thickness=1.3, width=6),
            hovertemplate="%{y:.3f}%<extra></extra>"))
        fig.add_hline(y=0, line_color="#9E9E9E", line_width=1)
        fig.update_layout(height=340, yaxis=dict(title="rata-rata return harian (%)"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with c2:
        ui.judul_bagian("Regresi |return|", "Kontrol volatilitas sebelumnya; galat baku Newey–West lag 5.")
        rg = data.baca("rq2_regresi_abs_return")
        rg = pd.DataFrame({"Variabel": rg["dummy"], "Koefisien (bps)": rg["koef_bps"].map(lambda v: ui.angka_id(v, 1)),
                           "p": rg["p"].map(lambda v: ui.angka_id(v, 4))})
        ui.tabel_html(rg, kolom_angka=("Koefisien (bps)", "p"))
        st.write("")
        ui.temuan("Hari berberita bergerak <b>lebih besar</b> (return absolut, simpangan baku, dan rentang high-low "
                  "lebih tinggi), tetapi <b>arah</b> rata-rata return-nya tidak berbeda dari hari tanpa berita.<br><br>"
                  "Hari dominan positif rata-rata +0,23% dan hari dominan negatif −0,31%. Kesesuaian arah ini hanya "
                  "muncul pada hari yang sama dan hilang bila hanya berita yang terbit saat bursa tutup yang dihitung, "
                  "sehingga skor tidak dapat dipakai langsung sebagai sinyal arah.")
