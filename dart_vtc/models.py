"""The classifiers. A temporal method chooses rows and weights; a model is trained on them.

Any scikit-learn classifier with `sample_weight` can be passed as it is: DARTVTC(model=LogisticRegression()).
For anything else, write a class like this one:

    class MyModel:
        input = "text"                              # x is a list of texts; "features": x is a feature matrix
        def fit(self, x, y, weight, year): ...      # y: 0 .. k-1; weight: multiply the loss of each text by it
        def predict(self, x, year): ...             # returns integers 0 .. k-1

    DARTVTC(model=MyModel())

`year` is the time feature, one row per text, or None if the method has none.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack, issparse
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.utils.validation import has_fit_parameter

from .core import SVM_C
from .registry import get, register


# ------------------------------------------------------------------ models on features
class SklearnModel:
    """Wrap a scikit-learn style classifier. The time feature becomes one or more extra columns: z = [x ; r].

    Parameters
    ----------
    estimator : scikit-learn classifier
        Its `fit` must accept `sample_weight`. It is copied, not changed.

    Raises
    ------
    ValueError
        If the classifier cannot use weights.
    """
    input = "features"

    def __init__(self, estimator):
        if not has_fit_parameter(estimator, "sample_weight"):
            raise ValueError(f"{type(estimator).__name__} does not accept sample_weight, which temporal methods need")
        self.estimator = clone(estimator)

    @staticmethod
    def _join(x, year):
        """Append the time feature to the features.

        Parameters
        ----------
        x : matrix (n, features)
            Sparse or dense.
        year : array (n,) or (n, columns), or None
            The time feature.

        Returns
        -------
        matrix (n, features + columns)
            Sparse if x is sparse. x itself if there is no time feature.
        """
        if year is None:
            return x
        columns = np.asarray(year, float).reshape(x.shape[0], -1)
        return hstack([x, csr_matrix(columns)], format="csr") if issparse(x) else np.hstack([x, columns])

    def fit(self, x, y, weight, year) -> None:
        """Train the classifier.

        Parameters
        ----------
        x : matrix (n, features)
            The training rows, replayed ones included.
        y : array of int (n,)
            Labels 0 .. k-1.
        weight : array (n,)
            Weight of each row.
        year : array or None
            The time feature.
        """
        self.estimator.fit(self._join(x, year), y, sample_weight=weight)

    def predict(self, x, year) -> np.ndarray:
        """Predict labels.

        Parameters
        ----------
        x : matrix (n, features)
            The rows to classify.
        year : array or None
            Their time feature; None if there was none in `fit`.

        Returns
        -------
        array of int (n,)
            Labels 0 .. k-1.
        """
        return self.estimator.predict(self._join(x, year))


@register("model", "svm")
def svm(seed: int) -> SklearnModel:
    """Linear SVM, the default. Fast, runs on a CPU, strong on TF-IDF.

    Parameters
    ----------
    seed : int
        Random seed.

    Returns
    -------
    SklearnModel
        A new, untrained model.
    """
    return SklearnModel(LinearSVC(C=SVM_C, max_iter=5000, random_state=seed))


@register("model", "logreg")
def logreg(seed: int) -> SklearnModel:
    """Logistic regression (C = 10). Runs on a CPU.

    Parameters
    ----------
    seed : int
        Random seed.

    Returns
    -------
    SklearnModel
        A new, untrained model.
    """
    return SklearnModel(LogisticRegression(C=10, solver="saga", tol=1e-2, max_iter=1000, random_state=seed))


@register("model", "sgd")
def sgd(seed: int) -> SklearnModel:
    """Linear SVM trained by stochastic gradient descent, for very large data. Runs on a CPU.

    Parameters
    ----------
    seed : int
        Random seed.

    Returns
    -------
    SklearnModel
        A new, untrained model.
    """
    return SklearnModel(SGDClassifier(alpha=1e-6, random_state=seed))


@register("model", "nb")
def nb(seed: int) -> SklearnModel:
    """Multinomial naive Bayes, the fastest model. Needs features without negative values.

    Parameters
    ----------
    seed : int
        Not used: nothing here is random.

    Returns
    -------
    SklearnModel
        A new, untrained model.
    """
    return SklearnModel(MultinomialNB(alpha=0.1))


@register("model", "xgboost")
def xgboost(seed: int) -> SklearnModel:
    """Boosted trees (300). Needs `pip install xgboost`; best with a few thousand features or embeddings.

    Parameters
    ----------
    seed : int
        Random seed.

    Returns
    -------
    SklearnModel
        A new, untrained model.
    """
    from xgboost import XGBClassifier
    return SklearnModel(XGBClassifier(n_estimators=300, tree_method="hist", random_state=seed))


# ------------------------------------------------------------------ models on texts
class EncoderModel:
    """A pretrained transformer, fine-tuned with sample weights and the time feature.

    h = encoder(text)[first token]
    z = tanh(W_h h + W_t r + b)          r: the time feature, passed through a linear layer
    p = softmax(W_o z)
    loss = mean(weight * cross-entropy)

    Needs `pip install torch transformers`, and a GPU for real data.

    Parameters
    ----------
    name : str
        A model on Hugging Face, e.g. "vinai/phobert-base-v2". PhoBERT expects word-segmented text.
    max_length : int
        Longer texts are cut to this many tokens. PhoBERT allows 256.
    epochs, batch_size, lr, weight_decay
        Training settings (AdamW).
    warmup : float
        Share of the steps in which the learning rate rises; then it falls to 0.
    seed : int
        Random seed.
    device : str, optional
        "cuda" or "cpu". Default: the GPU if there is one.
    tokenizer : tokenizer, optional
        Use this object instead of the tokenizer of `name`.
    encoder : function() -> model, optional
        Creates the encoder instead of loading `name`.

    Notes
    -----
    The drift signals are measured on TF-IDF also for this model. To improve: measure them on the encoder's vectors;
    pool all tokens instead of the first; add LoRA.

    Examples
    --------
    >>> from dart_vtc import DARTVTC, EncoderModel
    >>> model = DARTVTC(model=EncoderModel("vinai/phobert-base-v2", epochs=2))
    """
    input = "text"

    def __init__(self, name: str = "vinai/phobert-base-v2", max_length: int = 256, epochs: int = 3,
                 batch_size: int = 16, lr: float = 2e-5, weight_decay: float = 0.01, warmup: float = 0.1,
                 seed: int = 42, device: str | None = None, tokenizer=None, encoder=None):
        self.name = name
        self.max_length = max_length
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup = warmup
        self.seed = seed
        self.device = device
        self.tokenizer = tokenizer
        self.encoder = encoder

    def _build(self, classes: int, time_size: int) -> None:
        """Load the encoder and put the classification head on it. Sets `tok`, `net` and `dev`.

        Parameters
        ----------
        classes : int
            Number of labels.
        time_size : int
            Number of columns of the time feature; 0 if there is none.
        """
        import torch
        from torch import nn
        from transformers import AutoModel, AutoTokenizer
        self.tok = self.tokenizer or AutoTokenizer.from_pretrained(self.name)
        encoder = self.encoder() if self.encoder else AutoModel.from_pretrained(self.name)
        size = encoder.config.hidden_size

        class Net(nn.Module):
            """Encoder + head: (tokens, time feature) -> one score per label."""

            def __init__(self):
                super().__init__()
                self.encoder = encoder
                self.h = nn.Linear(size, size)                  # W_h h + b
                self.drop = nn.Dropout(0.1)
                self.r = nn.Sequential(nn.Linear(time_size, size), nn.Linear(size, size, bias=False)) if time_size else None
                self.out = nn.Linear(size, classes)             # W_o z

            def forward(self, batch, year):
                """batch: tokenizer output; year: tensor (texts, time_size) or None -> scores (texts, classes)."""
                first_token = self.encoder(**batch).last_hidden_state[:, 0]
                z = self.h(self.drop(first_token))
                if self.r is not None:
                    z = z + self.r(year)
                return self.out(self.drop(torch.tanh(z)))
        self.dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Net().to(self.dev)

    def _batch(self, x: list, year, rows) -> tuple:
        """Turn some texts into tensors.

        Parameters
        ----------
        x : list of str
            All texts.
        year : array or None
            The time feature of all texts.
        rows : array of int
            The texts of this batch.

        Returns
        -------
        tokens : dict of tensors
            Input of the encoder.
        time : tensor (len(rows), columns) or None
            Time feature of the batch.
        """
        import torch
        tokens = self.tok([x[i] for i in rows], truncation=True, max_length=self.max_length, padding=True,
                          return_tensors="pt")
        tokens = {key: value.to(self.dev) for key, value in tokens.items() if key != "token_type_ids"}
        if year is None:
            return tokens, None
        return tokens, torch.tensor(np.asarray(year)[rows], dtype=torch.float32).view(len(rows), -1).to(self.dev)

    def fit(self, x: list, y, weight, year) -> None:
        """Fine-tune the encoder.

        Parameters
        ----------
        x : list of str
            The training texts, replayed ones included.
        y : array of int (n,)
            Labels 0 .. k-1.
        weight : array (n,)
            Weight of each text in the loss.
        year : array or None
            The time feature.
        """
        import torch
        torch.manual_seed(self.seed)
        time_size = 0 if year is None else np.asarray(year).reshape(len(x), -1).shape[1]
        self._build(int(np.max(y)) + 1, time_size)
        rng = np.random.default_rng(self.seed)
        y = torch.as_tensor(np.asarray(y)).long()
        weight = torch.as_tensor(np.asarray(weight)).float()

        steps = self.epochs * -(-len(x) // self.batch_size)     # batches per epoch, rounded up
        warmup_steps = max(1, int(self.warmup * steps))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        def rate(step):
            """Share of the learning rate at this step: rises during the warm-up, then falls to 0."""
            return min((step + 1) / warmup_steps, max(0.0, (steps - step) / max(1, steps - warmup_steps)))
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
        amp = str(self.dev).startswith("cuda")                  # half precision on a GPU: faster, less memory
        scaler = torch.amp.GradScaler("cuda", enabled=amp)

        self.net.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(order), self.batch_size):
                rows = order[start:start + self.batch_size]
                tokens, time = self._batch(x, year, rows)
                with torch.autocast("cuda", enabled=amp):
                    scores = self.net(tokens, time)
                    loss = torch.nn.functional.cross_entropy(scores, y[rows].to(self.dev), reduction="none")
                    loss = (weight[rows].to(self.dev) * loss).mean()
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()

    def predict(self, x: list, year) -> np.ndarray:
        """Predict labels.

        Parameters
        ----------
        x : list of str
            The texts to classify.
        year : array or None
            Their time feature; None if there was none in `fit`.

        Returns
        -------
        array of int (n,)
            Labels 0 .. k-1.
        """
        import torch
        self.net.eval()
        predictions, size = [], 4 * self.batch_size             # no gradients, so larger batches fit
        with torch.no_grad():
            for start in range(0, len(x), size):
                tokens, time = self._batch(x, year, np.arange(start, min(start + size, len(x))))
                predictions.append(self.net(tokens, time).argmax(-1).cpu().numpy())
        return np.concatenate(predictions)


@register("model", "phobert")
def phobert(seed: int) -> EncoderModel:
    """PhoBERT base v2 with the settings of `EncoderModel`. Needs a GPU and word-segmented Vietnamese text.

    Parameters
    ----------
    seed : int
        Random seed.

    Returns
    -------
    EncoderModel
        A new, untrained model.
    """
    return EncoderModel("vinai/phobert-base-v2", seed=seed)


# ------------------------------------------------------------------ choosing a model
def build_model(model: Any, seed: int):
    """Turn what the user passed as `model` into a new, untrained model.

    Parameters
    ----------
    model : str, scikit-learn classifier, or object with `input`, `fit` and `predict`
        A name from `available("model")`, or the model itself. An object is copied, so it can be used again.
    seed : int
        Random seed for a model given by name. An object keeps its own.

    Returns
    -------
    object
        A model with `input`, `fit(x, y, weight, year)` and `predict(x, year)`.
    """
    if isinstance(model, str):
        return get("model", model)(seed)
    if hasattr(model, "input"):
        return deepcopy(model)
    return SklearnModel(model)
