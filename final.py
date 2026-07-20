"""
Final run: the two winning configurations from the pre-registered search,
across all five seeds, saving every test prediction so that per-category
tables can be computed afterwards without retraining.

BERTurk : lr 4e-5, batch 16, warmup 0.1, weight decay 0.01, 10 epochs,
          checkpoint selected on validation accuracy.
Baseline: TF-IDF char (2,5), sublinear_tf, min_df 1, class_weight balanced,
          LinearSVC C 0.5.
"""
import json
import os
import shutil
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

import ayar2  # reuse the verified data loading and splitting

HERE = os.path.dirname(os.path.abspath(__file__))
CIKTI = os.path.join(HERE, "final_tahminler.json")
CALISMA = os.path.join(HERE, "_final")
MODEL = "dbmdz/bert-base-turkish-cased"
SEEDS = [42, 43, 44, 45, 46]
BERT = dict(lr=4e-5, bs=16, wu=0.1, wd=0.01, epoch=10)
SVM = dict(analyzer="char", ngram=(2, 5), sublinear=True, min_df=1,
           class_weight="balanced", C=0.5)

tokenizer = AutoTokenizer.from_pretrained(MODEL)


def main():
    X, y, n_sinif = ayar2.veriyi_yukle()
    # recover the category names in the same index order used for the labels
    veri = json.load(open(os.path.join(HERE, "etiketli_veri.json"),
                          encoding="utf-8"))
    sayim = {}
    for v in veri:
        sayim[v["kategori"]] = sayim.get(v["kategori"], 0) + 1
    kategoriler = sorted({v["kategori"] for v in veri
                          if sayim[v["kategori"]] >= 2})

    cikti = {"meta": {"bert": BERT, "svm": {k: list(v) if isinstance(v, tuple)
                                            else v for k, v in SVM.items()},
                      "kategoriler": kategoriler, "seeds": SEEDS},
             "kosular": {}}

    for seed in SEEDS:
        t0 = time.time()
        X_tr, y_tr, X_val, y_val, X_te, y_te = ayar2.bol(X, y, seed)

        # ----- BERTurk -----
        shutil.rmtree(CALISMA, ignore_errors=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, num_labels=n_sinif)
        args = TrainingArguments(
            output_dir=CALISMA, num_train_epochs=BERT["epoch"],
            learning_rate=BERT["lr"], per_device_train_batch_size=BERT["bs"],
            per_device_eval_batch_size=64, warmup_ratio=BERT["wu"],
            weight_decay=BERT["wd"], eval_strategy="epoch",
            save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="accuracy",
            greater_is_better=True, logging_steps=2000, report_to=[],
            seed=seed, disable_tqdm=True)
        trainer = Trainer(
            model=model, args=args,
            train_dataset=ayar2.UrunDataset(X_tr, y_tr),
            eval_dataset=ayar2.UrunDataset(X_val, y_val),
            compute_metrics=ayar2.metrikler)
        trainer.train()
        egri = [(round(h["epoch"]), round(100 * h["eval_accuracy"], 2))
                for h in trainer.state.log_history if "eval_accuracy" in h]
        yb = np.argmax(trainer.predict(
            ayar2.UrunDataset(X_te, y_te)).predictions, axis=1).tolist()
        del model, trainer
        torch.cuda.empty_cache()
        shutil.rmtree(CALISMA, ignore_errors=True)

        # ----- Baseline -----
        vec = TfidfVectorizer(analyzer=SVM["analyzer"],
                              ngram_range=SVM["ngram"],
                              sublinear_tf=SVM["sublinear"],
                              min_df=SVM["min_df"])
        Xtr = vec.fit_transform(X_tr)
        ys = LinearSVC(C=SVM["C"], class_weight=SVM["class_weight"],
                       random_state=seed).fit(Xtr, y_tr).predict(
                           vec.transform(X_te)).tolist()

        cikti["kosular"][str(seed)] = {
            "y_true": list(map(int, y_te)), "y_bert": yb, "y_svm": ys,
            "bert_val_egrisi": egri,
            "bert_en_iyi_epoch": max(egri, key=lambda e: e[1])[0]}

        print(f"seed {seed}: BERTurk acc {100*accuracy_score(y_te, yb):.2f} "
              f"mF1 {100*f1_score(y_te, yb, average='macro'):.2f} | "
              f"SVM acc {100*accuracy_score(y_te, ys):.2f} "
              f"mF1 {100*f1_score(y_te, ys, average='macro'):.2f} "
              f"| {time.time()-t0:.0f} sn", flush=True)
        with open(CIKTI, "w", encoding="utf-8") as f:
            json.dump(cikti, f, ensure_ascii=False)

    print("BITTI ->", CIKTI, flush=True)


if __name__ == "__main__":
    main()
