"""
Uji Diebold-Mariano antar skenario dan tabel perbandingan akhir.

DM memakai loss kuadrat, varians jangka panjang Newey-West (lag h-1) dan
koreksi sampel kecil Harvey-Leybourne-Newbold. Random walk (opsional): harga t+5 = harga t.
Diuji pada periode uji Jul-Des 2025 dan pada prediksi WFV 6 fold yang digabung.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

from config import DIR_OUT, HORIZON

H = HORIZON
NAMA = {"RW": "Random walk", "S1": "S1 Baseline", "S4": "S4 Sentimen decay",
        "S5": "S5 Baseline + IHSG", "S6": "S6 IHSG + sentimen decay"}
SENTIMEN = {"S1": "-", "S4": "gabungan decay + has_news", "S5": "- (+IHSG)",
            "S6": "gabungan decay + has_news (+IHSG)"}
PAKAI_RW = True   # random walk opsional; ubah ke False bila tidak dipakai di TA
PASANGAN = [
    ("S4", "S1", "efek sentimen tanpa IHSG"),
    ("S5", "S1", "efek IHSG tanpa sentimen"),
    ("S6", "S5", "efek sentimen setelah IHSG"),
    ("S6", "S4", "efek IHSG setelah sentimen"),
] + ([(k, "RW", f"{k} vs random walk") for k in ["S1", "S4", "S5", "S6"]] if PAKAI_RW else [])


def dm_test(y, p1, p2, h=H):
    d = (np.asarray(y) - np.asarray(p1)) ** 2 - (np.asarray(y) - np.asarray(p2)) ** 2
    T, dbar = len(d), d.mean()
    if np.allclose(d, 0):
        return 0.0, 1.0, 0.0
    gamma0 = np.sum((d - dbar) ** 2) / T
    lrv = gamma0
    for k in range(1, h):
        lrv += 2 * np.sum((d[k:] - dbar) * (d[:T - k] - dbar)) / T
    if lrv <= 0:
        lrv = gamma0
    dm = dbar / np.sqrt(lrv / T)
    dm *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * (1 - tdist.cdf(abs(dm), df=T - 1))
    return float(dm), float(p), float(dbar)


def evaluasi(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MAPE": float(np.mean(np.abs(e / y)) * 100), "TAE": float(np.sum(np.abs(e)))}


def uji_pasangan(y, pred, kol, label):
    rows = []
    for a, b, ket in PASANGAN:
        if a not in kol or b not in kol:
            continue
        dm, p, dbar = dm_test(y, pred[kol[a]], pred[kol[b]])
        kesimpulan = "tidak berbeda signifikan" if p >= 0.05 else f"{NAMA[b] if dbar > 0 else NAMA[a]} lebih baik"
        rows.append({"data": label, "perbandingan": f"{a} vs {b} ({ket})", "DM": round(dm, 4),
                     "p_value": round(p, 4), "signifikan": "Ya" if p < 0.05 else "Tidak",
                     "kesimpulan": kesimpulan, "T": len(y)})
    return rows


def prediksi_wfv():
    """Prediksi WFV 6 fold digabung (lebih banyak observasi daripada periode uji saja)."""
    f = DIR_OUT / "wfv_predictions.csv"
    if not f.exists():
        return None
    w = pd.read_csv(f, parse_dates=["tanggal_target"])
    p = w.pivot(index="tanggal_target", columns="skenario", values="prediksi")
    p.columns = [f"pred_{c}" for c in p.columns]
    lain = w.drop_duplicates("tanggal_target").set_index("tanggal_target")[["aktual", "harga_awal"]]
    p = p.join(lain).dropna().reset_index()
    p["pred_RW"] = p["harga_awal"]
    return p


def main():
    pred = pd.read_csv(DIR_OUT / "final_predictions.csv", parse_dates=["tanggal"])
    y = pred["y_true"].values
    kol = {k: f"pred_{k}" for k in NAMA if f"pred_{k}" in pred.columns and (k != "RW" or PAKAI_RW)}
    print(f"Data uji: {len(pred)} hari")

    rows = uji_pasangan(y, pred, kol, "uji Jul-Des 2025")
    wfv = prediksi_wfv()
    if wfv is not None:
        rows += uji_pasangan(wfv["aktual"].values, wfv, kol, "WFV 6 fold gabungan")
    hasil_dm = pd.DataFrame(rows)
    hasil_dm.to_csv(DIR_OUT / "diebold_mariano_results.csv", index=False)
    print(hasil_dm[["data", "perbandingan", "DM", "p_value", "signifikan"]].to_string(index=False))

    perf = pd.DataFrame([{"model": NAMA[k], **evaluasi(y, pred[kol[k]])} for k in kol])
    perf.to_csv(DIR_OUT / "performa_final.csv", index=False)

    plt.figure(figsize=(11, 5))
    plt.plot(pred["tanggal"], y, color="black", lw=2, label="Aktual")
    for k, warna in [("S1", "#3498db"), ("S4", "#2ecc71"), ("S5", "#e67e22"), ("S6", "#9b59b6")]:
        if k in kol:
            plt.plot(pred["tanggal"], pred[kol[k]], color=warna, alpha=0.8, label=k)
    if "RW" in kol:
        plt.plot(pred["tanggal"], pred["pred_RW"], color="gray", ls="--", alpha=0.7, label="Random walk")
    plt.ylabel("Close adjusted (Rp)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(DIR_OUT / "dm_perbandingan_prediksi.png", dpi=150)
    plt.close()

    uji = hasil_dm[hasil_dm["data"] == "uji Jul-Des 2025"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(uji) + 1.5))
    posisi_y = range(len(uji))
    ax.axvspan(-1.96, 1.96, color="#bdc3c7", alpha=0.35, label="|DM| < 1,96")
    ax.axvline(0, color="gray", lw=0.8)
    ax.scatter(uji["DM"], posisi_y, color="#2c3e50", zorder=5, s=60)
    for i, r in enumerate(uji.itertuples()):
        ax.annotate(f"p={r.p_value:.2f}", (r.DM, i), textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax.set_yticks(list(posisi_y))
    ax.set_yticklabels(uji["perbandingan"], fontsize=8)
    ax.set_xlim(min(-2.6, uji["DM"].min() - 0.6), max(2.6, uji["DM"].max() + 1.2))
    ax.set_xlabel("Statistik DM (negatif = model pertama lebih baik)")
    n_sig = int((uji["signifikan"] == "Ya").sum())
    ax.set_title(f"Uji Diebold-Mariano (uji Jul-Des 2025): {n_sig} dari {len(uji)} signifikan")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    plt.savefig(DIR_OUT / "dm_significance.png", dpi=150)
    plt.close()

    wfv_sum = pd.read_csv(DIR_OUT / "wfv_summary.csv").set_index("skenario")
    final = pd.read_csv(DIR_OUT / "final_test_results.csv").pivot(index="skenario", columns="metric",
                                                                  values="ensemble")
    tabel = []
    for k in kol:
        dm1, p1, _ = dm_test(y, pred[kol[k]], pred[kol["S1"]]) if k not in ("S1", "RW") else (np.nan, np.nan, 0)
        dmn, pn, _ = (dm_test(y, pred[kol[k]], pred["pred_RW"]) if "RW" in kol and k != "RW"
                      else (np.nan, np.nan, 0))
        tabel.append({"skenario": k, "sentimen": SENTIMEN.get(k, "-"),
                      "WFV_MAE": wfv_sum.loc[k, "MAE_mean"], "WFV_RMSE": wfv_sum.loc[k, "RMSE_mean"],
                      "WFV_CV_MAE": wfv_sum.loc[k, "CV_MAE"],
                      **{f"Test_{m}": v for m, v in evaluasi(y, pred[kol[k]]).items()},
                      "Test_DirAcc": final.loc[k, "DirAcc"] if k in final.index else np.nan,
                      "DM_vs_S1": dm1, "p_vs_S1": p1, "DM_vs_RW": dmn, "p_vs_RW": pn})
    tabel = pd.DataFrame(tabel)
    tabel.round(4).to_csv(DIR_OUT / "tabel_perbandingan_skenario.csv", index=False)
    kolom = ["skenario", "WFV_MAE", "WFV_CV_MAE", "Test_MAE", "Test_RMSE", "Test_MAPE", "Test_TAE", "p_vs_S1", "p_vs_RW"]
    print("\n" + tabel[kolom].to_string(index=False, float_format=lambda v: f"{v:,.3f}", na_rep="-"))


if __name__ == "__main__":
    main()
