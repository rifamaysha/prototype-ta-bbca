"""
Semua grafik Bab III dan Bab IV naskah TA, dibuat ulang dari keluaran skrip 04, 06, 08 dan 09.

Jalankan setelah 08_analisis_berita_harga.py dan 09_eksplorasi_data.py (04 tidak perlu dijalankan ulang;
cukup ada outputs_final dari run resmi). Hasil: outputs_final/grafik_ta/*.png, lalu salin ke folder Overleaf.

Gaya: huruf serif Computer Modern (sama dengan naskah LaTeX), lebar = lebar teks naskah (14 cm),
tanpa judul di dalam gambar (judul ada di caption), koma desimal, warna hemat dan aman buta warna.
"""
import importlib
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image
from scipy import stats

from config import DIR_OUT, MULAI_DATA, TRAIN_END

warnings.filterwarnings("ignore", category=UserWarning)
a08 = importlib.import_module("08_analisis_berita_harga")
A = DIR_OUT / "analisis_berita_harga"
E = DIR_OUT / "eksplorasi_data"
G = DIR_OUT / "grafik_ta"
G.mkdir(exist_ok=True)

LEBAR = 5.5                                    # inci; \textwidth naskah = 21 cm - 4 cm - 3 cm = 14 cm
INK, ABU, ABU_M, ABU_T = "#1a1a1a", "#7f7f7f", "#bdbdbd", "#e6e6e6"
BIRU, JINGGA = "#1f4e79", "#b5541c"
SKEN = {"S1": "#0072B2", "S4": "#D55E00", "S5": "#009E73", "S6": "#CC79A7"}   # Okabe-Ito
MARK = {"S1": "o", "S4": "s", "S5": "^", "S6": "D"}
KELAS = {"Positive": ("Positif", BIRU), "Neutral": ("Netral", ABU), "Negative": ("Negatif", JINGGA)}
MEDIA = {"cnbc": ("CNBC Indonesia", "#1f4e79"), "bisnis": ("Bisnis.com", "#6f9bc6"), "kontan": ("Kontan", "#c9d9ea")}
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def gaya():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
        "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
        "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False, "legend.handlelength": 1.6, "lines.linewidth": 1.1,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def angka(x, d=0, tanda=False):
    """Format Indonesia dalam mathtext: 1.234,5 dan tanda minus asli."""
    s = f"{x:+,.{d}f}" if tanda else f"{x:,.{d}f}"
    s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    if s.lstrip("+-") == f"{0:.{d}f}".replace(".", ","):
        s = s.lstrip("+-")
    return "$" + s.replace(",", "{,}") + "$"


def fmt_sumbu(ax, d=0, sumbu="y", tanda=False):
    f = FuncFormatter(lambda x, _: angka(x, d, tanda))
    (ax.yaxis if sumbu == "y" else ax.xaxis).set_major_formatter(f)


def sumbu_tahun(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def sumbu_bulan(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: BULAN[mdates.num2date(x).month - 1]))


def huruf(ax, h, dx=-0.09, dy=1.03):
    ax.text(dx, dy, f"({h})", transform=ax.transAxes, fontsize=10, va="bottom", ha="left")


def ik_r(r, n):
    """Interval kepercayaan 95% korelasi Pearson (transformasi Fisher)."""
    z, se = np.arctanh(r), 1.96 / np.sqrt(np.asarray(n) - 3)
    return np.tanh(z - se), np.tanh(z + se)


def simpan(fig, nama):
    fig.savefig(G / nama, facecolor="white")
    plt.close(fig)
    # PNG tanpa kanal alfa: pdfLaTeX memproses PNG RGBA jauh lebih lambat (penting di Overleaf gratis)
    with Image.open(G / nama) as im:
        rgb = im.convert("RGB")
    rgb.save(G / nama, optimize=True, dpi=(300, 300))
    print("  ", nama)


def harga():
    px = a08.muat_harga()
    return px[px["tanggal"] >= pd.Timestamp(MULAI_DATA)].reset_index(drop=True)


# ----------------------------------------------------------------------------- Bab III
def g_harga_volume_return(px):
    fig, ax = plt.subplots(3, 1, figsize=(LEBAR, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1.2]})
    ax[0].plot(px["tanggal"], px["close"], color=INK, lw=0.9)
    ax[0].set_ylabel("Harga (Rp)")
    fmt_sumbu(ax[0])
    ax[1].vlines(px["tanggal"], 0, px["volume"] / 1e6, color=ABU, lw=0.5)
    ax[1].set_ylabel("Volume\n(juta lembar)")
    ax[2].vlines(px["tanggal"], 0, px["r"] * 100, color=INK, lw=0.4)
    ax[2].set_ylabel("Return (%)")
    fmt_sumbu(ax[2])
    uji = pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1)
    for a in ax:
        a.axvline(uji, color=ABU, lw=0.8, ls=":")
    ax[0].text(uji, ax[0].get_ylim()[1], " uji akhir", fontsize=9, color=ABU, va="top")
    sumbu_tahun(ax[2])
    fig.align_ylabels(ax)
    simpan(fig, "ta_eda_harga.png")


def g_distribusi_return(px):
    r = px["r"].dropna() * 100
    fig, ax = plt.subplots(1, 2, figsize=(LEBAR, 2.5))
    ax[0].hist(r, bins=60, density=True, color=ABU_M, edgecolor="white", lw=0.3)
    x = np.linspace(r.min(), r.max(), 300)
    ax[0].plot(x, stats.norm.pdf(x, r.mean(), r.std()), color=INK, lw=1, ls="--")
    ax[0].set_xlabel("Return harian (%)")
    ax[0].set_ylabel("Densitas")
    ax[0].legend([Line2D([], [], color=INK, ls="--")], ["normal, $\\mu$ dan $\\sigma$ sampel"], loc="upper left",
                 fontsize=8.5)
    fmt_sumbu(ax[0], 0, "x"); fmt_sumbu(ax[0], 1)
    (q, y), (b, a, _) = stats.probplot(r, dist="norm")
    ax[1].plot(q, y, "o", ms=2.2, mfc="none", mec=INK, mew=0.5)
    ax[1].plot(q, a + b * q, color=ABU, lw=1)
    ax[1].set_xlabel("Kuantil teoretis normal")
    ax[1].set_ylabel("Kuantil sampel (%)")
    fmt_sumbu(ax[1], 0, "x"); fmt_sumbu(ax[1], 0)
    huruf(ax[0], "a", -0.2); huruf(ax[1], "b", -0.2)
    fig.tight_layout(w_pad=2)
    simpan(fig, "ta_eda_distribusi_return.png")


def g_acf():
    d = pd.read_csv(E / "acf_return.csv")
    fig, ax = plt.subplots(1, 2, figsize=(LEBAR, 2.3), sharey=True)
    for a, kol, h in [(ax[0], "acf_return", "a"), (ax[1], "acf_abs_return", "b")]:
        a.axhspan(-d["batas_95"][0], d["batas_95"][0], color=ABU_T, lw=0)
        a.vlines(d["lag"], 0, d[kol], color=INK, lw=1)
        a.plot(d["lag"], d[kol], "o", ms=2.5, color=INK)
        a.axhline(0, color=INK, lw=0.6)
        a.set_xlabel("Lag (hari bursa)")
        a.set_xticks([1, 5, 10, 15, 20, 25, 30])
        huruf(a, h, -0.15 if h == "a" else -0.05)
    ax[0].set_ylabel("Autokorelasi")
    fmt_sumbu(ax[0], 2)
    ax[0].text(30, -d["batas_95"][0] - 0.01, "batas 95%", fontsize=8.5, color=ABU, ha="right", va="top")
    fig.tight_layout(w_pad=1.5)
    simpan(fig, "ta_eda_acf.png")


def g_volatilitas(px):
    v = px["r"].rolling(20).std() * np.sqrt(252) * 100
    fig, ax = plt.subplots(figsize=(LEBAR, 1.9))
    ax.plot(px["tanggal"], v, color=INK, lw=0.9)
    ax.axhline(v.median(), color=ABU, lw=0.8, ls="--")
    ax.text(1.005, v.median(), "median\n" + angka(v.median(), 1) + "%", transform=ax.get_yaxis_transform(),
            fontsize=8.5, color=ABU, va="center", ha="left")
    ax.set_ylabel("Volatilitas 20 hari,\ndisetahunkan (%)")
    ax.set_ylim(0, None)
    sumbu_tahun(ax)
    simpan(fig, "ta_eda_volatilitas.png")


def g_return_hari():
    d = pd.read_csv(E / "return_per_hari.csv")
    fig, ax = plt.subplots(figsize=(3.9, 2.3))
    x = np.arange(len(d))
    ax.errorbar(x, d["mean_%"], yerr=d["ik95_%"], fmt="o", color=INK, ms=4, capsize=2.5, lw=0.9)
    ax.axhline(0, color=ABU, lw=0.7)
    ax.set_xticks(x, [f"{h}\n" + angka(n) for h, n in zip(d["hari"], d["n"])])
    ax.set_xlim(-0.5, len(d) - 0.5)
    ax.set_ylabel("Rata-rata return (%)")
    fmt_sumbu(ax, 1)
    simpan(fig, "ta_eda_return_hari.png")


def g_cnbc_bulanan():
    d = pd.read_csv(E / "cnbc_per_bulan.csv")
    t = pd.PeriodIndex(d.iloc[:, 0], freq="M").to_timestamp()
    fig, ax = plt.subplots(figsize=(LEBAR, 1.8))
    ax.bar(t, d["artikel"], width=25, color=BIRU, lw=0)
    ax.set_ylabel("Artikel per bulan")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    sumbu_tahun(ax)
    simpan(fig, "ta_eda_cnbc_bulanan.png")


def g_panjang_teks():
    d = pd.read_csv(E / "cnbc_panjang_per_artikel.csv")
    fig, ax = plt.subplots(1, 2, figsize=(LEBAR, 2.2))
    lo, hi = d["kata_judul"].min(), d["kata_judul"].max()
    ax[0].hist(d["kata_judul"], bins=np.arange(lo - 0.5, hi + 1.5), color=ABU_M, edgecolor="white", lw=0.4)
    ax[0].set_xlabel("Jumlah kata judul")
    ax[1].hist(d["kata_isi"], bins=40, color=ABU_M, edgecolor="white", lw=0.3)
    ax[1].set_xlabel("Jumlah kata isi berita")
    for a, k, h in [(ax[0], "kata_judul", "a"), (ax[1], "kata_isi", "b")]:
        m = d[k].median()
        a.set_ylim(0, a.get_ylim()[1] * 1.15)
        a.axvline(m, color=INK, lw=0.9, ls="--")
        a.text(m, a.get_ylim()[1], " median " + angka(m, 0 if m == int(m) else 1), fontsize=8.5, va="top")
        huruf(a, h, -0.2)
    ax[0].set_ylabel("Jumlah artikel")
    fmt_sumbu(ax[1], 0, "x")
    fig.tight_layout(w_pad=2)
    simpan(fig, "ta_eda_panjang_teks.png")


def g_bigram():
    d = pd.read_csv(E / "cnbc_bigram_teratas.csv").head(15)[::-1]
    fig, ax = plt.subplots(figsize=(4.3, 3.3))
    ax.barh(d["bigram"], d["frekuensi"], color=ABU, height=0.65)
    ax.set_xlabel("Frekuensi pada isi 514 artikel")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    simpan(fig, "ta_eda_bigram.png")


def g_label_manual():
    d = pd.read_csv(E / "label_manual_per_tahun.csv", index_col=0).drop(index="total")
    fig, ax = plt.subplots(figsize=(4.3, 2.4))
    bawah = np.zeros(len(d))
    for k, (nama, w) in KELAS.items():
        ax.bar(d.index.astype(str), d[k], bottom=bawah, color=w, width=0.6, label=nama, edgecolor="white", lw=0.6)
        bawah += d[k].values
    ax.set_ylabel("Jumlah artikel")
    ax.legend(loc="upper right", fontsize=8.5)
    simpan(fig, "ta_eda_label_manual.png")


def g_kata_khas():
    d = pd.read_csv(E / "kata_khas_label_manual.csv")
    fig, ax = plt.subplots(1, 3, figsize=(LEBAR, 2.4), sharex=True)
    for a, (k, (nama, w)) in zip(ax, KELAS.items()):
        s = d[d["label"] == k].head(8)[::-1]
        a.barh(s["kata"], s["log_odds"], color=w, height=0.65)
        a.set_title(nama, fontsize=10, loc="left")
        a.tick_params(axis="y", length=0, labelsize=8.5)
        a.spines["left"].set_visible(False)
        fmt_sumbu(a, 0, "x")
    ax[1].set_xlabel("Log-odds dibandingkan dua label lain")
    fig.tight_layout(w_pad=0.8)
    simpan(fig, "ta_eda_kata_khas.png")


def g_jam_terbit():
    d = pd.read_csv(E / "jam_terbit_per_media.csv", index_col=0)
    fig, ax = plt.subplots(3, 1, figsize=(LEBAR, 3.7), sharex=True)
    for a, (k, (nama, w)) in zip(ax, MEDIA.items()):
        a.axvspan(9, 16, color=ABU_T, lw=0)
        a.bar(d.index + 0.5, d[k] / d[k].sum() * 100, width=0.85, color=BIRU, lw=0)
        a.axvline(16, color=INK, lw=0.8, ls="--")
        a.set_title(f"{nama}, " + angka(d[k].sum()) + " artikel", loc="left", fontsize=9, pad=2)
        a.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax[1].set_ylabel("Persentase artikel (%)")
    ax[0].text(12.5, 1.0, "jam bursa", transform=ax[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5,
               color=ABU)
    ax[0].text(16.2, 1.0, "batas 16.00 WIB", transform=ax[0].get_xaxis_transform(), ha="left", va="bottom",
               fontsize=8.5)
    fig.subplots_adjust(hspace=0.45)
    ax[2].set_xticks(range(0, 25, 3))
    ax[2].set_xlim(0, 24)
    ax[2].set_xlabel("Jam terbit (WIB)")
    simpan(fig, "ta_eda_jam_terbit.png")


def g_harga_berita(px):
    d = pd.read_csv(E / "artikel_per_bulan_media.csv")
    t = pd.PeriodIndex(d.iloc[:, 0], freq="M").to_timestamp() + pd.Timedelta(days=14)
    fig, ax = plt.subplots(2, 1, figsize=(LEBAR, 3.3), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    ax[0].plot(px["tanggal"], px["close"], color=INK, lw=0.9)
    ax[0].set_ylabel("Harga (Rp)")
    fmt_sumbu(ax[0])
    bawah = np.zeros(len(d))
    for k, (nama, w) in MEDIA.items():
        ax[1].bar(t, d[k], bottom=bawah, width=25, color=w, label=nama, lw=0)
        bawah += d[k].values
    ax[1].set_ylabel("Artikel per bulan")
    ax[1].set_ylim(0, bawah.max() * 1.3)
    ax[1].legend(ncol=3, loc="upper left", fontsize=8.5)
    sumbu_tahun(ax[1])
    fig.align_ylabels(ax)
    simpan(fig, "ta_eda_harga_berita.png")


# ----------------------------------------------------------------------------- Bab IV
def g_korelasi_lag():
    d = pd.read_csv(A / "rq1_korelasi_lag.csv")
    seri = [("cnbc", "CNBC Indonesia", "#6f9bc6", "o"), ("bisnis", "Bisnis.com", "#6f9bc6", "s"),
            ("kontan", "Kontan", "#6f9bc6", "^"), ("gabungan", "Gabungan", INK, "D")]
    lags = [-2, -1, 0, 1, 2, 3]
    fig, ax = plt.subplots(figsize=(LEBAR, 2.9))
    ax.axhline(0, color=ABU, lw=0.7)
    ax.axvspan(-0.5, 1.5, color=ABU_T, lw=0)          # lag negatif: return sebelum berita
    for j, (k, nama, w, m) in enumerate(seri):
        s = d[d["seri"] == k].set_index("lag").reindex(lags)
        x = np.arange(len(lags)) + (j - 1.5) * 0.17
        lo, hi = ik_r(s["pearson"].values, s["n"].values)
        ax.vlines(x, lo, hi, color=w, lw=0.9)
        sig = s["q_BH"].values < 0.05
        ax.plot(x[sig], s["pearson"].values[sig], m, color=w, ms=5, mec=w, ls="none")
        ax.plot(x[~sig], s["pearson"].values[~sig], m, color="white", ms=5, mec=w, mew=0.9, ls="none")
    ax.set_xticks(range(len(lags)), [angka(v) for v in lags])
    ax.set_xlim(-0.5, len(lags) - 0.5)
    ax.set_xlabel("Lag $k$ (hari bursa terhadap hari informasi $\\tau$)")
    ax.set_ylabel("Korelasi Pearson $r$")
    fmt_sumbu(ax, 1)
    h = [Line2D([], [], marker=m, color=w, ls="none", ms=5) for _, _, w, m in seri]
    h += [Line2D([], [], marker="o", color="white", mec=ABU, ls="none", ms=5)]
    ax.legend(h, [s[1] for s in seri] + ["tidak signifikan (BH)"], ncol=5, loc="lower left",
              bbox_to_anchor=(0, 1.0), fontsize=8.5, columnspacing=1.0, handletextpad=0.3)
    simpan(fig, "ta_korelasi_lag.png")


def g_korelasi_jam():
    d = pd.read_csv(A / "rq1_korelasi_jam_terbit.csv")
    urut = [("sesi 1 09-12", "Sesi 1 (09-12)"), ("sesi 2 12-16", "Sesi 2 (12-16)"),
            ("malam 16-24", "Malam (16-24)"), ("pra-buka 00-09", "Pra-buka (00-09)"),
            ("akhir pekan", "Akhir pekan"), ("libur bursa", "Libur bursa")]
    fig, ax = plt.subplots(figsize=(LEBAR, 2.9))
    for i, (k, _) in enumerate(urut):
        for dy, tgt, w, isi in [(0.17, "r hari sebelum tau", ABU, "white"), (-0.17, "r hari tau", BIRU, BIRU)]:
            r = d[(d["jendela"] == k) & (d["target"] == tgt)].iloc[0]
            lo, hi = ik_r(r["pearson"], r["n"])
            ax.hlines(i + dy, lo, hi, color=w, lw=0.9)
            ax.plot(r["pearson"], i + dy, "o", color=isi, mec=w, mew=0.9, ms=5)
    ax.axvline(0, color=ABU, lw=0.7)
    ax.axhline(1.5, color=ABU, lw=0.6, ls=":")
    n = d[d["target"] == "r hari tau"].set_index("jendela")["n"]
    ax.set_yticks(range(len(urut)), [f"{lab}, $n$ = " + angka(n[k]) for k, lab in urut])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.text(1.0, 0.5, "bursa buka ", transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=8.5, color=ABU)
    ax.text(1.0, 3.5, "bursa tutup ", transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=8.5, color=ABU)
    ax.set_xlabel("Korelasi Pearson $r$ (garis: interval kepercayaan 95%)")
    fmt_sumbu(ax, 1, "x")
    h = [Line2D([], [], marker="o", color="white", mec=ABU, ls="none", ms=5),
         Line2D([], [], marker="o", color=BIRU, ls="none", ms=5)]
    ax.legend(h, ["return hari bursa sebelum $\\tau$", "return hari informasi $\\tau$"], ncol=2,
              loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5)
    simpan(fig, "ta_korelasi_jam_terbit.png")


def g_ecdf():
    d = pd.read_csv(DIR_OUT / "dataset_model_gabungan.csv")
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    for flag, lab, w, ls in [(1, "hari dengan berita", BIRU, "-"), (0, "hari tanpa berita dalam dataset", ABU, "--")]:
        x = np.sort(d.loc[d["has_news"] == flag, "return"].abs().dropna() * 100)
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=w, ls=ls, lw=1.2,
                label=f"{lab} ($n$ = " + angka(len(x)) + ")")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Return absolut harian (%)")
    ax.set_ylabel("Proporsi kumulatif")
    fmt_sumbu(ax, 0, "x"); fmt_sumbu(ax, 1)
    ax.legend(loc="lower right", fontsize=8.5)
    simpan(fig, "ta_ecdf_abs_return.png")


def g_return_kelas():
    fig, ax = plt.subplots(1, 2, figsize=(LEBAR, 2.6), sharey=True)
    urut = ["Positive", "Neutral", "Negative", "Tanpa berita"]
    for a, f, h in [(ax[0], "rq2_return_per_kelas.csv", "a"), (ax[1], "rq2_return_per_kelas_pra_sesi.csv", "b")]:
        d = pd.read_csv(A / f).set_index("kelas").loc[urut]
        for i, k in enumerate(urut):
            w = KELAS.get(k, ("", ABU_M))[1]
            a.errorbar(i, d.loc[k, "rata2_return_%"], yerr=d.loc[k, "ik95_%"], fmt="o", color=w,
                       mfc=w if k != "Tanpa berita" else "white", mec=w if k != "Tanpa berita" else ABU,
                       ecolor=w if k != "Tanpa berita" else ABU, ms=5, capsize=2.5, lw=0.9)
        a.axhline(0, color=ABU, lw=0.7)
        a.set_xticks(range(4), [KELAS.get(k, ("Tanpa\nberita",))[0] + "\n" + angka(d.loc[k, "n"]) for k in urut],
                     fontsize=8.5, va="top")
        a.set_xlim(-0.5, 3.5)
        huruf(a, h, -0.16 if h == "a" else -0.05)
    ax[0].set_ylabel("Rata-rata return harian (%)")
    fmt_sumbu(ax[0], 1)
    fig.tight_layout(w_pad=1.5)
    simpan(fig, "ta_return_kelas.png")


def g_wfv_fold():
    w = pd.read_csv(DIR_OUT / "wfv_results.csv")
    s = pd.read_csv(DIR_OUT / "wfv_results_per_seed.csv")
    folds = np.arange(1, 7)
    periode = ["Jul-Des\n2022", "Jan-Jun\n2023", "Jul-Des\n2023", "Jan-Jun\n2024", "Jul-Des\n2024", "Jan-Jun\n2025"]
    fig, ax = plt.subplots(figsize=(LEBAR, 2.9))
    rw = w[w["skenario"] == "RW"].set_index("fold")["MAE"].reindex(folds)
    ax.bar(folds, rw, width=0.8, color=ABU_T, lw=0, label="random walk")
    for j, k in enumerate(SKEN):
        e = w[w["skenario"] == k].set_index("fold")["MAE"].reindex(folds)
        g = s[s["skenario"] == k].groupby("fold")["MAE"]
        x = folds + (j - 1.5) * 0.15
        ax.vlines(x, g.min().reindex(folds), g.max().reindex(folds), color=SKEN[k], lw=0.9)
        ax.plot(x, e, MARK[k], color=SKEN[k], ms=4.5, ls="none", label=k)
    ax.set_xticks(folds, [f"Fold {f}\n{p}" for f, p in zip(folds, periode)], fontsize=8)
    ax.set_ylabel("MAE (Rp)")
    ax.set_ylim(0, max(rw.max(), s["MAE"].max()) * 1.06)
    fmt_sumbu(ax)
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, columnspacing=1.2)
    simpan(fig, "ta_wfv_fold.png")


def g_real_vs_prediksi():
    d = pd.read_csv(DIR_OUT / "final_predictions.csv", parse_dates=["tanggal"])
    p = d[[f"pred_{k}" for k in SKEN]]
    fig, ax = plt.subplots(2, 1, figsize=(LEBAR, 4.4), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    ax[0].fill_between(d["tanggal"], p.min(axis=1), p.max(axis=1), color="#9cc3e4", lw=0)
    ax[0].plot(d["tanggal"], p.mean(axis=1), color=BIRU, lw=1, label="LSTM (rata-rata dan rentang S1, S4, S5, S6)")
    ax[0].plot(d["tanggal"], d["pred_RW"], color=ABU, lw=1, ls="--", label="random walk ($\\hat P_{t+5}=P_t$)")
    ax[0].plot(d["tanggal"], d["y_true"], color=INK, lw=1.1, label="harga aktual $P_{t+5}$")
    ax[0].set_ylabel("Harga (Rp)")
    fmt_sumbu(ax[0])
    ax[0].legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, columnspacing=1.0)
    for k in SKEN:
        ax[1].plot(d["tanggal"], (d[f"pred_{k}"] - d["y_true"]).abs().cumsum() / 1000, color=SKEN[k], lw=1, label=k)
    ax[1].plot(d["tanggal"], (d["pred_RW"] - d["y_true"]).abs().cumsum() / 1000, color=INK, lw=1.2, ls="--",
               label="RW")
    ax[1].set_ylabel("Akumulasi error\nabsolut (ribu Rp)")
    fmt_sumbu(ax[1])
    ax[1].legend(ncol=5, loc="upper left", fontsize=8.5, columnspacing=1.0)
    sumbu_bulan(ax[1])
    ax[1].set_xlabel("Tanggal target, 2025")
    fig.align_ylabels(ax)
    simpan(fig, "ta_real_vs_prediksi.png")


def g_prediksi_return():
    d = pd.read_csv(DIR_OUT / "final_predictions.csv", parse_dates=["tanggal"])
    akt = (d["y_true"] / d["harga_awal"] - 1) * 100
    fig, ax = plt.subplots(1, 2, figsize=(LEBAR, 2.6), gridspec_kw={"width_ratios": [1.7, 1]})
    ax[0].plot(d["tanggal"], akt, color=ABU_M, lw=0.9, label="aktual")
    for k in SKEN:
        ax[0].plot(d["tanggal"], (d[f"pred_{k}"] / d["harga_awal"] - 1) * 100, color=SKEN[k], lw=1, label=k)
    ax[0].axhline(0, color=INK, lw=0.6)
    ax[0].set_ylabel("Return $t$ ke $t+5$ (%)")
    fmt_sumbu(ax[0])
    sumbu_bulan(ax[0])
    ax[0].legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, columnspacing=1.0,
                 handlelength=1.2)
    data = [(d[f"pred_{k}"] / d["harga_awal"] - 1) * 100 for k in SKEN] + [akt]
    b = ax[1].boxplot(data, tick_labels=list(SKEN) + ["aktual"], widths=0.55, patch_artist=True, showfliers=False,
                      medianprops={"color": INK, "lw": 1}, whiskerprops={"lw": 0.7}, capprops={"lw": 0.7})
    for kotak, w in zip(b["boxes"], list(SKEN.values()) + [ABU_M]):
        kotak.set_facecolor(w); kotak.set_alpha(0.8); kotak.set_linewidth(0.6)
    ax[1].axhline(0, color=INK, lw=0.6)
    ax[1].tick_params(axis="x", labelsize=8.5)
    ax[1].set_ylabel("Return 5 hari (%)")
    fmt_sumbu(ax[1])
    huruf(ax[0], "a", -0.14); huruf(ax[1], "b", -0.2)
    fig.tight_layout(w_pad=1.5)
    simpan(fig, "ta_prediksi_return.png")


def g_mae_horizon():
    d = pd.read_csv(DIR_OUT / "multi_horizon.csv")
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    for k in SKEN:
        ax.plot(d["horizon"], d[f"{k}_MAE"], marker=MARK[k], color=SKEN[k], ms=4, lw=1, label=k)
    ax.plot(d["horizon"], d["RW_MAE"], color=INK, ls="--", lw=1.2, label="random walk")
    ax.set_xticks(d["horizon"], [f"$t+{h}$" for h in d["horizon"]])
    ax.set_xlabel("Horizon prediksi")
    ax.set_ylabel("MAE (Rp)")
    fmt_sumbu(ax)
    ax.legend(loc="upper left", fontsize=8.5)
    simpan(fig, "ta_mae_horizon.png")


def main():
    gaya()
    px = harga()
    print("Bab III:")
    g_harga_volume_return(px); g_distribusi_return(px); g_acf(); g_volatilitas(px); g_return_hari()
    g_cnbc_bulanan(); g_panjang_teks(); g_bigram(); g_label_manual(); g_kata_khas(); g_jam_terbit()
    g_harga_berita(px)
    print("Bab IV:")
    g_korelasi_lag(); g_korelasi_jam(); g_ecdf(); g_return_kelas(); g_wfv_fold(); g_real_vs_prediksi()
    g_prediksi_return(); g_mae_horizon()
    print("Tersimpan di:", G)


if __name__ == "__main__":
    main()
