"""
Symmetric hyperparameter search for BERTurk, so that it is tuned on the same
validation data that was used to tune the Linear SVM's C.

Stage 1: on seed 42, search learning rate x batch size, 8 epochs, and select
         the configuration with the best validation accuracy.
Stage 2: run the winning configuration across all five seeds and compare it
         against the Linear SVM on the identical splits.

Checkpoint selection uses validation accuracy throughout; the test set is only
ever touched for the final measurement.
"""
import json
import os
import shutil
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

HERE = os.path.dirname(os.path.abspath(__file__))
VERI = os.path.join(HERE, "etiketli_veri.json")
CIKTI = os.path.join(HERE, "ayar_sonuclari.json")
CALISMA = os.path.join(HERE, "_ayar")
MODEL = "dbmdz/bert-base-turkish-cased"
MAX_LEN = 64
MAX_EPOCH = 8
SEEDS = [42, 43, 44, 45, 46]
IZGARA = [(lr, bs) for lr in (2e-5, 3e-5, 5e-5) for bs in (16, 8)]
C_GRID = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

tokenizer = AutoTokenizer.from_pretrained(MODEL)


def veriyi_yukle():
    with open(VERI, "r", encoding="utf-8") as f:
        veri = json.load(f)
    sayim = {}
    for v in veri:
        sayim[v["kategori"]] = sayim.get(v["kategori"], 0) + 1
    veri = [v for v in veri if sayim[v["kategori"]] >= 2]
    kategoriler = sorted({v["kategori"] for v in veri})
    idx = {k: i for i, k in enumerate(kategoriler)}
    return ([v["metin"] for v in veri],
            [idx[v["kategori"]] for v in veri], len(kategoriler))


def bol(X, y, seed):
    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tv, y_tv, test_size=0.1, random_state=seed, stratify=y_tv)
    return X_tr, y_tr, X_val, y_val, X_te, y_te


class UrunDataset(Dataset):
    def __init__(self, metinler, etiketler):
        self.enc = tokenizer(metinler, truncation=True, padding="max_length",
                             max_length=MAX_LEN)
        self.etiketler = etiketler

    def __len__(self):
        return len(self.etiketler)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.etiketler[i])
        return item


def metrikler(pred):
    return {"accuracy": accuracy_score(pred.label_ids,
                                       np.argmax(pred.predictions, axis=1))}


def egit(X_tr, y_tr, X_val, y_val, X_te, y_te, n_sinif, seed, lr, bs):
    shutil.rmtree(CALISMA, ignore_errors=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=n_sinif)
    args = TrainingArguments(
        output_dir=CALISMA,
        num_train_epochs=MAX_EPOCH,
        learning_rate=lr,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=64,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=1000,
        report_to=[],
        seed=seed,
        disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=args,
                      train_dataset=UrunDataset(X_tr, y_tr),
                      eval_dataset=UrunDataset(X_val, y_val),
                      compute_metrics=metrikler)
    trainer.train()
    egri = [(round(h["epoch"]), round(100 * h["eval_accuracy"], 2))
            for h in trainer.state.log_history if "eval_accuracy" in h]
    en_iyi = max(egri, key=lambda e: e[1])
    y_pred = np.argmax(trainer.predict(UrunDataset(X_te, y_te)).predictions,
                       axis=1)
    del model, trainer
    torch.cuda.empty_cache()
    shutil.rmtree(CALISMA, ignore_errors=True)
    return {"val_egrisi": egri, "en_iyi_epoch": en_iyi[0],
            "en_iyi_val_acc": en_iyi[1],
            "test_acc": round(100 * accuracy_score(y_te, y_pred), 2),
            "test_macro_f1": round(100 * f1_score(y_te, y_pred,
                                                  average="macro"), 2)}


def svm(X_tr, y_tr, X_val, y_val, X_te, y_te, seed, analyzer, ngram):
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram)
    Xtr, Xval, Xte = (vec.fit_transform(X_tr), vec.transform(X_val),
                      vec.transform(X_te))
    en_iyi, en_iyi_C = -1.0, 1.0
    for C in C_GRID:
        s = accuracy_score(y_val, LinearSVC(C=C, random_state=seed)
                           .fit(Xtr, y_tr).predict(Xval))
        if s > en_iyi:
            en_iyi, en_iyi_C = s, C
    p = LinearSVC(C=en_iyi_C, random_state=seed).fit(Xtr, y_tr).predict(Xte)
    return {"C": en_iyi_C,
            "test_acc": round(100 * accuracy_score(y_te, p), 2),
            "test_macro_f1": round(100 * f1_score(y_te, p,
                                                  average="macro"), 2)}


def main():
    X, y, n_sinif = veriyi_yukle()
    cikti = {"meta": {"max_epoch": MAX_EPOCH, "izgara": [list(g) for g in IZGARA],
                      "seeds": SEEDS, "n_kategori": n_sinif},
             "asama1": {}, "asama2": {}}

    # ---------- Stage 1: configuration search on seed 42 ----------
    print("=" * 78 + "\nASAMA 1 - seed 42 validation uzerinde konfigurasyon aramasi\n" + "=" * 78,
          flush=True)
    X_tr, y_tr, X_val, y_val, X_te, y_te = bol(X, y, 42)
    print(f"train {len(X_tr)} | val {len(X_val)} | test {len(X_te)}\n", flush=True)

    for lr, bs in IZGARA:
        t0 = time.time()
        r = egit(X_tr, y_tr, X_val, y_val, X_te, y_te, n_sinif, 42, lr, bs)
        cikti["asama1"][f"lr={lr:g},bs={bs}"] = r
        print(f"lr={lr:g} bs={bs:<3} -> val {r['en_iyi_val_acc']:6.2f} "
              f"(epoch {r['en_iyi_epoch']}) | test {r['test_acc']:6.2f} "
              f"| {time.time() - t0:.0f} sn", flush=True)
        print(f"    val egrisi: {r['val_egrisi']}", flush=True)
        with open(CIKTI, "w", encoding="utf-8") as f:
            json.dump(cikti, f, ensure_ascii=False, indent=2)

    kazanan = max(cikti["asama1"].items(), key=lambda kv: kv[1]["en_iyi_val_acc"])
    ad = kazanan[0]
    lr_k = float(ad.split(",")[0].split("=")[1])
    bs_k = int(ad.split("=")[-1])
    cikti["meta"]["kazanan"] = ad
    print(f"\n>>> KAZANAN KONFIGURASYON: {ad} "
          f"(val {kazanan[1]['en_iyi_val_acc']:.2f}, "
          f"epoch {kazanan[1]['en_iyi_epoch']})\n", flush=True)

    # ---------- Stage 2: winning configuration across all seeds ----------
    print("=" * 78 + f"\nASAMA 2 - {ad} ile 5 seed\n" + "=" * 78, flush=True)
    for seed in SEEDS:
        t0 = time.time()
        X_tr, y_tr, X_val, y_val, X_te, y_te = bol(X, y, seed)
        b = egit(X_tr, y_tr, X_val, y_val, X_te, y_te, n_sinif, seed,
                 lr_k, bs_k)
        sc = svm(X_tr, y_tr, X_val, y_val, X_te, y_te, seed, "char", (3, 5))
        sw = svm(X_tr, y_tr, X_val, y_val, X_te, y_te, seed, "word", (1, 2))
        cikti["asama2"][str(seed)] = {"BERTurk": b, "SVM_char": sc,
                                      "SVM_word": sw}
        print(f"seed {seed}: BERTurk {b['test_acc']:6.2f} "
              f"(epoch {b['en_iyi_epoch']}, macroF1 {b['test_macro_f1']:.2f}) | "
              f"SVMchar {sc['test_acc']:6.2f} | SVMword {sw['test_acc']:6.2f} "
              f"| {time.time() - t0:.0f} sn", flush=True)
        with open(CIKTI, "w", encoding="utf-8") as f:
            json.dump(cikti, f, ensure_ascii=False, indent=2)

    print("\nBITTI ->", CIKTI, flush=True)


if __name__ == "__main__":
    main()
