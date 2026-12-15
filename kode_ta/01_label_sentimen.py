"""
Pelabelan sentimen berita (CNBC, Bisnis.com, Kontan) dengan IndoBERT hasil fine-tuning.

Teks panjang dipecah jadi beberapa chunk (512 token, stride 128, maks 4 chunk),
lalu probabilitas tiap chunk dirata-rata. Setting ini sama dengan inferensi CNBC.
Progres disimpan ke checkpoint, jadi kalau terhenti bisa dilanjutkan.
"""
import re

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import DIR_HASIL, DIR_MODEL, FILE_BERITA, FILE_BERITA_SENTIMEN

MAX_LENGTH = 512
STRIDE = 128
MAX_CHUNKS = 4
BATCH_ARTIKEL = 16
SIMPAN_TIAP = 25
CHECKPOINT = DIR_HASIL / "checkpoint_proba.csv"


def pilih_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def teks_artikel(row):
    teks = row.get("comment")
    if not isinstance(teks, str) or not teks.strip():
        teks = f"{row.get('judul') or ''}. {row.get('body') or ''}"
    return re.sub(r"\s+", " ", teks).strip()


def prediksi_batch(texts, tokenizer, model, device):
    enc = tokenizer(texts, max_length=MAX_LENGTH, stride=STRIDE, truncation=True,
                    padding="longest", return_overflowing_tokens=True, return_tensors="pt")
    sample_map = enc.pop("overflow_to_sample_mapping").numpy()

    # ambil maksimal 4 chunk pertama tiap artikel
    keep, jumlah = [], {}
    for i, s in enumerate(sample_map):
        jumlah[s] = jumlah.get(s, 0) + 1
        if jumlah[s] <= MAX_CHUNKS:
            keep.append(i)
    sample_map = sample_map[keep]
    inputs = {k: v[keep].to(device) for k, v in enc.items()
              if k in ("input_ids", "attention_mask", "token_type_ids")}

    with torch.no_grad():
        proba = torch.softmax(model(**inputs).logits.float(), dim=-1).cpu().numpy()

    hasil = np.zeros((len(texts), proba.shape[1]))
    np.add.at(hasil, sample_map, proba)
    return hasil / np.bincount(sample_map, minlength=len(texts))[:, None]


def main():
    device = pilih_device()
    print("Device:", device)
    tokenizer = AutoTokenizer.from_pretrained(DIR_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(DIR_MODEL).to(device).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    kol_p = [f"p_{l.lower()}" for l in labels]

    df = pd.read_excel(FILE_BERITA, sheet_name="scraped_data",
                       dtype={"sentiment": object, "sentiment_manual": object})
    texts = [teks_artikel(r) for r in df.to_dict("records")]
    print(f"{len(df)} artikel")

    if CHECKPOINT.exists():
        ck = pd.read_csv(CHECKPOINT)
        print(f"Lanjut dari checkpoint ({len(ck)} artikel sudah diproses)")
    else:
        ck = pd.DataFrame(columns=["idx"] + kol_p)
    sudah = set(ck["idx"].astype(int))
    todo = sorted((i for i in range(len(df)) if i not in sudah), key=lambda i: len(texts[i]))
    batches = [todo[i:i + BATCH_ARTIKEL] for i in range(0, len(todo), BATCH_ARTIKEL)]

    baru = []
    for n, idx in enumerate(tqdm(batches, desc="Inferensi"), 1):
        proba = prediksi_batch([texts[i] for i in idx], tokenizer, model, device)
        baru += [{"idx": i, **dict(zip(kol_p, p))} for i, p in zip(idx, proba)]
        if n % SIMPAN_TIAP == 0 or n == len(batches):
            ck = pd.concat([ck, pd.DataFrame(baru)], ignore_index=True)
            ck.to_csv(CHECKPOINT, index=False)
            baru = []

    ck = ck.drop_duplicates("idx").set_index("idx").sort_index()
    proba = ck.loc[range(len(df)), kol_p].to_numpy(dtype=float)

    df["sentiment_pred"] = [labels[i] for i in proba.argmax(1)]
    for j, k in enumerate(kol_p):
        df[k] = proba[:, j].round(4)
    df["sentiment_score"] = (df["p_positive"] - df["p_negative"]).round(4)

    kosong = df["sentiment"].isna() | (df["sentiment"].astype(str).str.strip() == "")
    df.loc[kosong, "sentiment"] = df.loc[kosong, "sentiment_pred"]
    ada_manual = df["sentiment_manual"].notna() & (df["sentiment_manual"].astype(str).str.strip() != "")
    df["sentiment_final"] = np.where(ada_manual, df["sentiment_manual"], df["sentiment_pred"])

    print(pd.crosstab(df["sumber"], df["sentiment_pred"], margins=True))

    karakter_ilegal = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    for c in df.select_dtypes(object).columns:
        df[c] = df[c].map(lambda v: karakter_ilegal.sub(" ", v) if isinstance(v, str) else v)
    df.to_excel(FILE_BERITA_SENTIMEN, sheet_name="scraped_data", index=False)
    print("Tersimpan:", FILE_BERITA_SENTIMEN)


if __name__ == "__main__":
    main()
