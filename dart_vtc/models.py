"""Models that a temporal method can train. The default is the linear SVM of the paper.

Any scikit-learn classifier whose fit accepts sample_weight can be used directly: DARTVTC(model=LogisticRegression()).
For another model write a class with

    input = "features"  or  "text"             what x is: a feature matrix, or a list of texts
    fit(x, y, weight, year)                    y: integers 0..k-1; weight: one number per row, use it in the loss;
                                               year: time feature, one row per text, or None if the method has none   
    predict(x, year) -> integers

and register a function(seed) that creates it, or pass an object of the class.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, hstack, issparse
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.utils.validation import has_fit_parameter

from .core import SVM_C
from .registry import get, register


class SklearnModel:
    """A scikit-learn style classifier; the year is one more feature: z = [v ; r] (Section 3.3)."""
    input = "features"

    def __init__(self, estimator):
        if not has_fit_parameter(estimator, "sample_weight"):
            raise ValueError(f"{type(estimator).__name__} does not accept sample_weight, which temporal methods need")
        self.estimator = clone(estimator)

    @staticmethod
    def _join(x, year):
        if year is None:
            return x
        r = np.asarray(year, float).reshape(x.shape[0], -1)
        return hstack([x, csr_matrix(r)], format="csr") if issparse(x) else np.hstack([x, r])

    def fit(self, x, y, weight, year):
        self.estimator.fit(self._join(x, year), y, sample_weight=weight)

    def predict(self, x, year):
        return self.estimator.predict(self._join(x, year))


@register("model", "svm")
def svm(seed):
    return SklearnModel(LinearSVC(C=SVM_C, max_iter=5000, random_state=seed))


@register("model", "logreg")
def logreg(seed):
    return SklearnModel(LogisticRegression(C=10, solver="saga", tol=1e-2, max_iter=1000, random_state=seed))


@register("model", "sgd")
def sgd(seed):
    return SklearnModel(SGDClassifier(alpha=1e-6, random_state=seed))


@register("model", "nb")
def nb(seed):
    return SklearnModel(MultinomialNB(alpha=0.1))


@register("model", "xgboost")
def xgboost(seed):
    from xgboost import XGBClassifier
    return SklearnModel(XGBClassifier(n_estimators=300, tree_method="hist", random_state=seed))


class EncoderModel:
    """A pretrained encoder from Hugging Face with the head of Section 3.3.

    z = tanh(W_h h + W_t r + b),  p = softmax(W_o z),  loss = mean(weight * cross-entropy)
    h: vector of the first token; r: normalized year, passed through a linear layer.
    """
    input = "text"

    def __init__(self, name="vinai/phobert-base-v2", max_length=256, epochs=3, batch_size=16, lr=2e-5,
                 weight_decay=0.01, warmup=0.1, seed=42, device=None, tokenizer=None, encoder=None):
        self.name, self.max_length, self.epochs, self.batch_size = name, max_length, epochs, batch_size
        self.lr, self.weight_decay, self.warmup, self.seed, self.device = lr, weight_decay, warmup, seed, device
        self.tokenizer, self.encoder = tokenizer, encoder           # objects to use in place of `name`

    def _build(self, classes, time_size):
        import torch
        from torch import nn
        from transformers import AutoModel, AutoTokenizer
        self.tok = self.tokenizer or AutoTokenizer.from_pretrained(self.name)
        encoder = self.encoder() if self.encoder else AutoModel.from_pretrained(self.name)
        size = encoder.config.hidden_size

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder, self.h, self.drop = encoder, nn.Linear(size, size), nn.Dropout(0.1)
                self.r = nn.Sequential(nn.Linear(time_size, size), nn.Linear(size, size, bias=False)) if time_size else None
                self.out = nn.Linear(size, classes)

            def forward(self, batch, year):
                z = self.h(self.drop(self.encoder(**batch).last_hidden_state[:, 0]))
                if self.r is not None:
                    z = z + self.r(year)
                return self.out(self.drop(torch.tanh(z)))
        self.dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Net().to(self.dev)

    def _batch(self, x, year, rows):
        import torch
        b = self.tok([x[i] for i in rows], truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
        r = None if year is None else torch.tensor(np.asarray(year)[rows], dtype=torch.float32).view(len(rows), -1).to(self.dev)
        return {k: v.to(self.dev) for k, v in b.items() if k != "token_type_ids"}, r

    def fit(self, x, y, weight, year):
        import torch
        torch.manual_seed(self.seed)
        self._build(int(np.max(y)) + 1, 0 if year is None else np.asarray(year).reshape(len(x), -1).shape[1])
        rng, y = np.random.default_rng(self.seed), torch.as_tensor(np.asarray(y)).long()
        weight = torch.as_tensor(np.asarray(weight)).float()
        steps = self.epochs * -(-len(x) // self.batch_size)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        up = max(1, int(self.warmup * steps))
        plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / up, max(0.0, (steps - s) / max(1, steps - up))))
        amp = str(self.dev).startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        self.net.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(x))
            for k in range(0, len(order), self.batch_size):
                rows = order[k:k + self.batch_size]
                batch, r = self._batch(x, year, rows)
                with torch.autocast("cuda", enabled=amp):
                    ce = torch.nn.functional.cross_entropy(self.net(batch, r), y[rows].to(self.dev), reduction="none")
                    loss = (weight[rows].to(self.dev) * ce).mean()
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                plan.step()

    def predict(self, x, year):
        import torch
        self.net.eval()
        out, size = [], 4 * self.batch_size
        with torch.no_grad():
            for k in range(0, len(x), size):
                batch, r = self._batch(x, year, np.arange(k, min(k + size, len(x))))
                out.append(self.net(batch, r).argmax(-1).cpu().numpy())
        return np.concatenate(out)


@register("model", "phobert")
def phobert(seed):
    return EncoderModel("vinai/phobert-base-v2", seed=seed)


def build_model(model, seed):
    """Name, scikit-learn classifier, or object with fit/predict -> a new, untrained model."""
    if isinstance(model, str):
        return get("model", model)(seed)
    if hasattr(model, "input"):
        from copy import deepcopy
        return deepcopy(model)
    return SklearnModel(model)
