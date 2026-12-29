"""Static baselines: trained once on the years before the target year, without adaptation.

    python run_static.py --model svm --data news.parquet --years 2023 2024 2025

Each target year keeps 10% of its training years as a development set, as for PhoBERT.
"""
import argparse
import os
import tempfile

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from dart_vtc import scores
from dart_vtc.core import MAX_FEATURES, MIN_DF, NGRAMS, SEED, SVM_C


def split(df, year):
    train, dev = train_test_split(df[df.year < year].reset_index(drop=True), test_size=0.1, random_state=SEED)
    return train, dev, df[df.year == year]


def svm(train, dev, test):
    m = make_pipeline(TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=NGRAMS, min_df=MIN_DF, sublinear_tf=True),
                      LinearSVC(C=SVM_C, random_state=SEED))
    return m.fit(train.content, train.label).predict(test.content)


def fasttext(train, dev, test):
    import fasttext as ft
    names = sorted(train.label.unique())
    one_line = lambda t: " ".join(str(t).split())
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as f:
        f.writelines(f"__label__{names.index(l)} {one_line(t)}\n" for l, t in zip(train.label, train.content))
    m = ft.train_supervised(input=f.name, lr=0.5, epoch=15, wordNgrams=2, dim=300, loss="softmax", thread=4)
    os.remove(f.name)
    return [names[int(m.predict(one_line(t))[0][0].replace("__label__", ""))] for t in test.content]


def phobert(train, dev, test):
    """PhoBERT-base-v2 with LoRA (r = 8), maximum length 128, three epochs."""
    import numpy as np
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from sklearn.metrics import f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments)
    name, labels = "vinai/phobert-base-v2", sorted(train.label.unique())
    tok = AutoTokenizer.from_pretrained(name, use_fast=False)

    def encode(d):
        e = Dataset.from_dict(dict(text=d.content.tolist(), labels=[labels.index(l) for l in d.label]))
        return e.map(lambda b: tok(b["text"], truncation=True, max_length=128), batched=True, remove_columns=["text"])
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(labels))
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.1, bias="none"))
    args = TrainingArguments(output_dir="outputs/phobert", num_train_epochs=3, per_device_train_batch_size=8,
                             per_device_eval_batch_size=32, gradient_accumulation_steps=2, learning_rate=1e-5,
                             warmup_steps=300, weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch",
                             load_best_model_at_end=True, metric_for_best_model="f1", save_total_limit=2,
                             fp16=torch.cuda.is_available(), report_to="none")
    tr = Trainer(model=model, args=args, train_dataset=encode(train), eval_dataset=encode(dev),
                 data_collator=DataCollatorWithPadding(tok), callbacks=[EarlyStoppingCallback(1)],
                 compute_metrics=lambda p: dict(f1=f1_score(p.label_ids, p.predictions.argmax(-1), average="macro")))
    tr.train()
    return np.array(labels)[tr.predict(encode(test)).predictions.argmax(-1)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["svm", "fasttext", "phobert"], default="svm")
    p.add_argument("--data", default="news.parquet")
    p.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025])
    a = p.parse_args()
    df = pd.read_parquet(a.data)
    for y in a.years:
        train, dev, test = split(df, y)
        print(dict(model=a.model, year=y, **scores(test.label, globals()[a.model](train, dev, test))), flush=True)
