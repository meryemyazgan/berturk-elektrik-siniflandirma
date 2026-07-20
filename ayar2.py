"""
Wider, PRE-REGISTERED search for both models. The grids below are fixed before
any test-set number is looked at, and every selection decision is made on the
validation split only. The test set is measured once, at the end, for the
single winning configuration of each model.

BERTurk grid   : lr x batch x warmup, weight_decay 0.01, 10 epochs,
                 checkpoint chosen by validation accuracy;
                 then class-weighted loss tried on top of the winner.
Baseline grid  : analyzer x ngram x sublinear_tf x min_df x class_weight x C,
                 the same validation split driving the choice.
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
CIKTI = os.path.join(HERE, "ayar2_sonuclari.json")
CALISMA = os.path.join(HERE, "_ayar2")
MODEL = "dbmdz/bert-base-turkish-cased"
MAX_LEN = 64          # truncates only 0.49% of titles, verified on the data
MAX_EPOCH = 10
SEEDS = [42, 43, 44, 45, 46]

# ---- pre-registered grids -------------------------------------------------
BERT_IZGARA = [(lr, bs, wu)
               for lr in (2e-5, 3e-5, 4e-5)
               for bs in (16, 32)
               for wu in (0.0, 0.1)]
WEIGHT_DECAY = 0.01

SVM_IZGARA = [(an, ng, sub, mdf, cw)
              for an, ng in [("char", (2, 5)), ("char", (3, 5)),
                             ("char", (3, 6)), ("char_wb", (3, 5)),
                             ("word", (1, 2))]
              for sub in (True, False)
              for mdf in (1, 2)
              for cw in (None, "balanced")]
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


class AgirlikliTrainer(Trainer):
    """Trainer with an optional class-weighted cross-entropy loss."""

    def __init__(self, sinif_agirlik=None, **kw):
        super().__init__(**kw)
        self.sinif_agirlik = sinif_agirlik

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        etiket = inputs.pop("labels")
        cikti = model(**inputs)
        w = (self.sinif_agirlik.to(cikti.logits.device)
             if self.sinif_agirlik is not None else None)
        kayip = torch.nn.functional.cross_entropy(cikti.logits, etiket,
                                                  weight=w)
        return (kayip, cikti) if return_outputs else kayip


def metrikler(pred):
    return {"accuracy": accuracy_score(pred.label_ids,
                                       np.argmax(pred.predictions, axis=1))}


def egit(X_tr, y_tr, X_val, y_val, X_te, y_te, n_sinif, seed, lr, bs, wu,
         agirlikli=False):
    shutil.rmtree(CALISMA, ignore_errors=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=n_sinif)
    args = TrainingArguments(
        output_dir=CALISMA, num_train_epochs=MAX_EPOCH, learning_rate=lr,
        per_device_train_batch_size=bs, per_device_eval_batch_size=64,
        warmup_ratio=wu, weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="accuracy",
        greater_is_better=True, logging_steps=2000, report_to=[], seed=seed,
        disable_tqdm=True,
    )
    agirlik = None
    if agirlikli:
        say = np.bincount(y_tr, minlength=n_sinif).astype(np.float64)
        agirlik = torch.tensor(len(y_tr) / (n_sinif * np.maximum(say, 1)),
                               dtype=torch.float)
    trainer = AgirlikliTrainer(
        sinif_agirlik=agirlik, model=model, args=args,
        train_dataset=UrunDataset(X_tr, y_tr),
        eval_dataset=UrunDataset(X_val, y_val), compute_metrics=metrikler)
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
            "val_acc": en_iyi[1],
            "test_acc": round(100 * accuracy_score(y_te, y_pred), 2),
            "test_macro_f1": round(100 * f1_score(y_te, y_pred,
                                                  average="macro"), 2)}


def svm_ara(X_tr, y_tr, X_val, y_val, X_te, y_te, seed, sabit=None):
    """Full grid when `sabit` is None, otherwise evaluate that one config."""
    izgara = SVM_IZGARA if sabit is None else [tuple(sabit[:5])]
    en = {"val_acc": -1.0}
    for an, ng, sub, mdf, cw in izgara:
        vec = TfidfVectorizer(analyzer=an, ngram_range=tuple(ng),
                              sublinear_tf=sub, min_df=mdf)
        Xtr = vec.fit_transform(X_tr)
        Xval, Xte = vec.transform(X_val), vec.transform(X_te)
        C_list = C_GRID if sabit is None else [sabit[5]]
        for C in C_list:
            m = LinearSVC(C=C, class_weight=cw, random_state=seed).fit(Xtr,
                                                                       y_tr)
            v = round(100 * accuracy_score(y_val, m.predict(Xval)), 2)
            if v > en["val_acc"]:
                p = m.predict(Xte)
                en = {"val_acc": v, "konfig": [an, list(ng), sub, mdf, cw, C],
                      "test_acc": round(100 * accuracy_score(y_te, p), 2),
                      "test_macro_f1": round(100 * f1_score(y_te, p,
                                                            average="macro"),
                                             2)}
    return en


def main():
    X, y, n_sinif = veriyi_yukle()
    cikti = {"meta": {"max_epoch": MAX_EPOCH, "weight_decay": WEIGHT_DECAY,
                      "bert_izgara": len(BERT_IZGARA),
                      "svm_izgara": len(SVM_IZGARA) * len(C_GRID),
                      "seeds": SEEDS},
             "asama1_bert": {}, "asama1_svm": {}, "asama2": {}}

    X_tr, y_tr, X_val, y_val, X_te, y_te = bol(X, y, 42)
    print(f"seed 42 | train {len(X_tr)} val {len(X_val)} test {len(X_te)}",
          flush=True)

    # ---------- Stage 1a: BERTurk grid ----------
    print("\n" + "=" * 78 + f"\nASAMA 1a - BERTurk ({len(BERT_IZGARA)} konfig)\n"
          + "=" * 78, flush=True)
    for lr, bs, wu in BERT_IZGARA:
        t0 = time.time()
        r = egit(X_tr, y_tr, X_val, y_val, X_te, y_te, n_sinif, 42, lr, bs, wu)
        cikti["asama1_bert"][f"lr={lr:g},bs={bs},wu={wu:g}"] = r
        print(f"lr={lr:g} bs={bs:<3} wu={wu:g} -> val {r['val_acc']:6.2f} "
              f"(epoch {r['en_iyi_epoch']:<2}) | {time.time()-t0:.0f} sn",
              flush=True)
        with open(CIKTI, "w", encoding="utf-8") as f:
            json.dump(cikti, f, ensure_ascii=False, indent=2)

    ad, en_iyi = max(cikti["asama1_bert"].items(),
                     key=lambda kv: kv[1]["val_acc"])
    lr_k = float(ad.split(",")[0].split("=")[1])
    bs_k = int(ad.split(",")[1].split("=")[1])
    wu_k = float(ad.split(",")[2].split("=")[1])
    print(f"\n>>> en iyi (agirliksiz): {ad}  val {en_iyi['val_acc']:.2f}",
          flush=True)

    # ---------- Stage 1b: class-weighted loss on the winner ----------
    t0 = time.time()
    rw = egit(X_tr, y_tr, X_val, y_val, X_te, y_te, n_sinif, 42, lr_k, bs_k,
              wu_k, agirlikli=True)
    cikti["asama1_bert"][ad + ",agirlikli"] = rw
    print(f"{ad} + sinif agirlikli -> val {rw['val_acc']:6.2f} "
          f"(epoch {rw['en_iyi_epoch']}) | {time.time()-t0:.0f} sn", flush=True)
    agirlikli_k = rw["val_acc"] > en_iyi["val_acc"]
    print(f">>> BERT KAZANAN: {ad}"
          f"{' + sinif agirlikli' if agirlikli_k else ''}", flush=True)

    # ---------- Stage 1c: baseline grid ----------
    print("\n" + "=" * 78 +
          f"\nASAMA 1c - baseline ({len(SVM_IZGARA)*len(C_GRID)} konfig)\n"
          + "=" * 78, flush=True)
    t0 = time.time()
    s = svm_ara(X_tr, y_tr, X_val, y_val, X_te, y_te, 42)
    cikti["asama1_svm"] = s
    print(f">>> SVM KAZANAN: {s['konfig']}  val {s['val_acc']:.2f} "
          f"| {time.time()-t0:.0f} sn", flush=True)
    cikti["meta"]["bert_kazanan"] = ad + (",agirlikli" if agirlikli_k else "")
    cikti["meta"]["svm_kazanan"] = s["konfig"]
    with open(CIKTI, "w", encoding="utf-8") as f:
        json.dump(cikti, f, ensure_ascii=False, indent=2)

    # ---------- Stage 2: both winners across all seeds ----------
    print("\n" + "=" * 78 + "\nASAMA 2 - iki kazanan, 5 seed\n" + "=" * 78,
          flush=True)
    for seed in SEEDS:
        t0 = time.time()
        a, b, c, d, e, f_ = bol(X, y, seed)
        rb = egit(a, b, c, d, e, f_, n_sinif, seed, lr_k, bs_k, wu_k,
                  agirlikli=agirlikli_k)
        rs = svm_ara(a, b, c, d, e, f_, seed, sabit=s["konfig"])
        cikti["asama2"][str(seed)] = {"BERTurk": rb, "SVM": rs}
        print(f"seed {seed}: BERTurk {rb['test_acc']:6.2f} "
              f"(macroF1 {rb['test_macro_f1']:5.2f}, epoch "
              f"{rb['en_iyi_epoch']:<2}) | SVM {rs['test_acc']:6.2f} "
              f"(macroF1 {rs['test_macro_f1']:5.2f}) | {time.time()-t0:.0f} sn",
              flush=True)
        with open(CIKTI, "w", encoding="utf-8") as f:
            json.dump(cikti, f, ensure_ascii=False, indent=2)

    print("\nBITTI ->", CIKTI, flush=True)


if __name__ == "__main__":
    main()
