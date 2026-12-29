"""DART-VTC: drift-aware replay and temporal adaptation for text classification.

    DARTVTC             the method of the paper; fit(X, y, time), predict(X, time); every part can be exchanged
    TemporalClassifier  the same with another temporal method, e.g. method="recency"
    benchmark           compare methods and models on future periods
    dart_samples        rows and weights of DART for your own training loop
    register, available add your own signal, replay, model or method; list what exists

core.py: the DART core · methods.py: temporal methods · models.py: models · benchmark.py: evaluation
"""
from .benchmark import benchmark, scores
from .classifier import DARTVTC, TemporalClassifier, dart_samples, to_period
from .core import TrainingData, drift_table
from .methods import DART, Method
from .models import EncoderModel, SklearnModel
from .registry import available, register

__version__ = "1.0.0"
__all__ = ["DARTVTC", "TemporalClassifier", "DART", "Method", "EncoderModel", "SklearnModel", "TrainingData", "benchmark",
           "scores", "dart_samples", "drift_table", "to_period", "register", "available", "show_versions"]


def show_versions():
    """Print the versions that a bug report needs."""
    import platform

    import numpy
    import pandas
    import scipy
    import sklearn
    print(f"dart-vtc {__version__} | python {platform.python_version()} | numpy {numpy.__version__} | "
          f"pandas {pandas.__version__} | scipy {scipy.__version__} | scikit-learn {sklearn.__version__} | {platform.system()}")
