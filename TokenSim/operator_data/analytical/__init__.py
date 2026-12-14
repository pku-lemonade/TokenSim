"""Analytical (roofline-style) latency estimators, one per device family."""

from TokenSim.dtypes import dtype_size_bytes
from TokenSim.operator_data.analytical.base import (
    _BUILTINS,
    AnalyticalEstimate,
    AnalyticalModel,
    Calibration,
    analytical_model_for,
)

from .gpu import GenericRooflineModel, GPURooflineModel
from .groq import GroqTSPModel

for _model in (GPURooflineModel(), GenericRooflineModel(), GroqTSPModel()):
    _BUILTINS[_model.family] = _model

__all__ = [
    "AnalyticalEstimate",
    "AnalyticalModel",
    "Calibration",
    "analytical_model_for",
    "dtype_size_bytes",
]
