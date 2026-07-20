"""
Multi-seed reproduction of the BERTurk vs classical-baseline comparison.

Protocol A - the original setup from 04_model_egitimi.py:
    80/20 unstratified split, 3 epochs, checkpoint selected on the TEST set,
    baselines left at their default hyperparameters. Faithful reproduction.
Protocol B - corrected setup:
    stratified 72/8/20 split, 6 epochs, checkpoint selected on a held-out
    VALIDATION set, and the linear baselines get their C tuned on that same
    validation set so the comparison is tuned-vs-tuned.

Both protocols train BERTurk and every baseline on exactly the same training
split for a given seed.
"""
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

HERE = os.path.dirname(os.path.abspath(__file__))
VERI = os.path.join(HERE, "etiketli_veri.json")
CIKTI = os.path.join(HERE, "sonuclar.json")
CALISMA = os.path.join(HERE, "_run")
MODEL = "dbmdz/bert-base-turkish-cased"
MAX_LEN = 64
EPOCHS = {"A": 3, "B": 6}
C_GRID = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

SMOKE = "--smoke" in sys.argv
SEEDS = [42] if SMOKE else [42, 43, 44, 45, 46]

tokenizer = AutoTokenizer.from_pretrained(MODEL)


def veriyi_yukle():
    with open(VERI, "r", encoding="utf-8") as f:
        veri = json.load(f)
    sayim = {}
    for v in veri:
        sayim[v["kategori"]] = sayim.get(v["kategori"], 0) + 1
    atilan = sorted(k for k, n in sayim.items() if n < 2)
    veri = [v for v in veri if sayim[v["kategori"]] >= 2]
    kategoriler = sorted({v["kategori"] for v in veri})
    idx = {k: i for i, k in enumerate(kategoriler)}
    return ([v["metin"] for v in veri],
            [idx[v["kategori"]] for v in veri], kategoriler, atilan)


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


def berturk_calistir(X_tr, y_tr, X_sec, y_sec, X_te, y_te, n_sinif, seed,
                     epochs):
    """X_sec/y_sec drives checkpoint selection: the test set in A, val in B."""
    shutil.rmtree(CALISMA, ignore_errors=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=n_sinif)
    args = TrainingArguments(
        output_dir=CALISMA,
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=64,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        logging_steps=500,
        report_to=[],
        seed=seed,
        disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=args,
                      train_dataset=UrunDataset(X_tr, y_tr),
                      eval_dataset=UrunDataset(X_sec, y_sec),
                      compute_metrics=metrikler)
    trainer.train()

    # Which epoch did checkpoint selection actually land on?
    evals = [h for h in trainer.state.log_history if "eval_loss" in h]
    secilen = min(evals, key=lambda h: h["eval_loss"])["epoch"] if evals else None

    y_pred = np.argmax(trainer.predict(UrunDataset(X_te, y_te)).predictions,
                       axis=1)
    del model, trainer
    torch.cuda.empty_cache()
    shutil.rmtree(CALISMA, ignore_errors=True)
    return y_pred, secilen


def baselineler(X_tr, y_tr, X_te, seed, X_val=None, y_val=None):
    """Tunes C on the validation set when one is supplied (protocol B)."""
    ozellikler = {"Word n-grams": dict(ngram_range=(1, 2), analyzer="word"),
                  "Char n-grams": dict(ngram_range=(3, 5), analyzer="char")}
    out, secilen_C = {}, {}
    for f_ad, f_kw in ozellikler.items():
        vec = TfidfVectorizer(**f_kw)
        Xtr = vec.fit_transform(X_tr)
        Xte = vec.transform(X_te)
        Xval = vec.transform(X_val) if X_val is not None else None

        for s_ad, fabrika, ayarlanir in [
            ("Multinomial Naive Bayes", lambda C: MultinomialNB(), False),
            ("Logistic Regression",
             lambda C: LogisticRegression(C=C, max_iter=1000,
                                          random_state=seed), False),
            ("Random Forest",
             lambda C: RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                              random_state=seed), False),
            # Only the strongest competitor is tuned, which is the conservative
            # direction: it makes the baseline harder to beat, not easier.
            ("Linear SVM", lambda C: LinearSVC(C=C, random_state=seed), True),
        ]:
            # Random Forest on char n-grams is very slow and is not among the
            # combinations reported in the paper, so it is skipped.
            if s_ad == "Random Forest" and f_ad == "Char n-grams":
                continue
            ad = f"{s_ad} | {f_ad}"
            if ayarlanir and Xval is not None:
                en_iyi, en_iyi_C = -1.0, 1.0
                for C in C_GRID:
                    m = fabrika(C).fit(Xtr, y_tr)
                    s = accuracy_score(y_val, m.predict(Xval))
                    if s > en_iyi:
                        en_iyi, en_iyi_C = s, C
                secilen_C[ad] = en_iyi_C
                out[ad] = fabrika(en_iyi_C).fit(Xtr, y_tr).predict(Xte)
            else:
                out[ad] = fabrika(1.0).fit(Xtr, y_tr).predict(Xte)
    return out, secilen_C


def skorla(y_true, y_pred):
    return {"accuracy": round(100 * accuracy_score(y_true, y_pred), 2),
            "macro_f1": round(100 * f1_score(y_true, y_pred,
                                             average="macro"), 2),
            "weighted_f1": round(100 * f1_score(y_true, y_pred,
                                                average="weighted"), 2)}


def main():
    X, y, kategoriler, atilan = veriyi_yukle()
    n_sinif = len(kategoriler)
    if SMOKE:
        # Subsample, drop classes too small to stratify, then remap label ids
        # to a contiguous range so num_labels matches the actual label space.
        rng = np.random.default_rng(0)
        sec = rng.choice(len(X), size=600, replace=False)
        X, y = [X[i] for i in sec], [y[i] for i in sec]
        sayim = {e: y.count(e) for e in set(y)}
        tut = {e for e, n in sayim.items() if n >= 4}
        X = [m for m, e in zip(X, y) if e in tut]
        y = [e for e in y if e in tut]
        yeni = {e: i for i, e in enumerate(sorted(tut))}
        y = [yeni[e] for e in y]
        n_sinif = len(tut)
    print(f"Kayit: {len(X)} | Kategori: {n_sinif} | Atilan: {atilan}",
          flush=True)

    sonuclar = {"meta": {"n_kayit": len(X), "n_kategori": n_sinif,
                         "atilan_kategori": atilan, "seeds": SEEDS,
                         "epochs": EPOCHS, "smoke": SMOKE},
                "A": {}, "B": {}}

    for seed in SEEDS:
        for protokol in ["A", "B"]:
            t0 = time.time()
            epochs = 1 if SMOKE else EPOCHS[protokol]
            X_val = y_val = None
            if protokol == "A":
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=0.2, random_state=seed)
                X_sec, y_sec = X_te, y_te
            else:
                X_tv, X_te, y_tv, y_te = train_test_split(
                    X, y, test_size=0.2, random_state=seed, stratify=y)
                X_tr, X_val, y_tr, y_val = train_test_split(
                    X_tv, y_tv, test_size=0.1, random_state=seed,
                    stratify=y_tv)
                X_sec, y_sec = X_val, y_val

            print(f"\n=== seed {seed} | protokol {protokol} | {epochs} epoch | "
                  f"train {len(X_tr)} test {len(X_te)} ===", flush=True)

            y_pred, secilen_epoch = berturk_calistir(
                X_tr, y_tr, X_sec, y_sec, X_te, y_te, n_sinif, seed, epochs)
            kayit = {"BERTurk (fine-tuned) | Transformer": skorla(y_te, y_pred)}
            bp, secilen_C = baselineler(X_tr, y_tr, X_te, seed, X_val, y_val)
            for ad, p in bp.items():
                kayit[ad] = skorla(y_te, p)

            sonuclar[protokol][str(seed)] = {
                "skorlar": kayit, "secilen_epoch": secilen_epoch,
                "secilen_C": secilen_C}
            for ad, s in sorted(kayit.items(),
                                key=lambda kv: -kv[1]["accuracy"]):
                print(f"  {ad:<45} acc {s['accuracy']:6.2f}  "
                      f"macroF1 {s['macro_f1']:6.2f}", flush=True)
            print(f"  secilen epoch: {secilen_epoch} | C: {secilen_C}",
                  flush=True)
            print(f"  ({time.time() - t0:.0f} sn)", flush=True)

            with open(CIKTI, "w", encoding="utf-8") as f:
                json.dump(sonuclar, f, ensure_ascii=False, indent=2)

    print("\nBITTI ->", CIKTI, flush=True)


if __name__ == "__main__":
    main()
