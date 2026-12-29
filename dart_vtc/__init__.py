"""DART-VTC: a frame for text classifiers that adapt to change over time.

Start here
    DARTVTC             the classifier: fit(texts, labels, time), predict(texts, time)
    benchmark           compare methods and models on future periods
    available           list the parts that can be exchanged
    describe            read what a part does, with its code

Build your own
    register            give a new signal, replay strategy, time feature, model or method a name
    TrainingData        what a new part receives
    Method              base class of a new temporal method
    DART                the method behind DARTVTC, to pass to `benchmark`
    TemporalClassifier  any other method as a classifier
    dart_samples        rows and weights of DART for your own training loop

The code
    core.py             drift signals, drift table, time features, replay
    methods.py          DART and the methods to compare with
    models.py           SVM, other scikit-learn models, transformers
    classifier.py       fit and predict
    benchmark.py        evaluation
    registry.py         names of the parts

>>> import dart_vtc
>>> "prototype_boundary" in dart_vtc.available("replay")
True
"""
from .benchmark import Result, benchmark, scores
from .classifier import DARTVTC, TemporalClassifier, dart_samples, to_period
from .core import TrainingData, drift_table
from .methods import DART, Method
from .models import EncoderModel, SklearnModel
from .registry import available, describe, register

__version__ = "1.1.0"
__all__ = ["DARTVTC", "benchmark", "available", "describe", "register", "TrainingData", "Method", "DART",
           "TemporalClassifier", "dart_samples", "drift_table", "EncoderModel", "SklearnModel", "Result", "scores",
           "to_period", "show_versions"]


def show_versions() -> None:
    """Print the versions that a bug report needs.

    Returns
    -------
    None
        One line is printed: dart-vtc, Python, numpy, pandas, scipy, scikit-learn and the operating system.
    """
    import platform

    import numpy
    import pandas
    import scipy
    import sklearn
    print(f"dart-vtc {__version__} | python {platform.python_version()} | numpy {numpy.__version__} | "
          f"pandas {pandas.__version__} | scipy {scipy.__version__} | scikit-learn {sklearn.__version__} | {platform.system()}")
