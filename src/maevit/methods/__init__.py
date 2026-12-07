"""Lightning modules: what is trained, how it is optimised and logged."""

from maevit.methods.base import BaseModule, OptimConfig
from maevit.methods.classification import FineTune, ImageClassifier, LinearProbe
from maevit.methods.mae import MAEPretrainer
from maevit.methods.parametrization import MuP, Parametrization, StandardParametrization

__all__ = [
    "BaseModule",
    "FineTune",
    "ImageClassifier",
    "LinearProbe",
    "MAEPretrainer",
    "MuP",
    "OptimConfig",
    "Parametrization",
    "StandardParametrization",
]
