"""Simplified training interface for YOLO models."""

from .api import Detection, DetectionResult, GlassboxYOLO, InferenceConfig, TrainingResult
from .config import SimplifiedConfig, load_config
from .core.utils import WeightLoadingPolicy, WeightLoadReport
from .pipeline import SimplifiedYoloPipeline, run_training
from .weights import PretrainedModel, WeightFormat, download_weights, resolve_weights

__all__ = [
    "Detection",
    "DetectionResult",
    "GlassboxYOLO",
    "InferenceConfig",
    "TrainingResult",
    "WeightLoadingPolicy",
    "WeightLoadReport",
    "PretrainedModel",
    "WeightFormat",
    "download_weights",
    "resolve_weights",
    "SimplifiedConfig",
    "SimplifiedYoloPipeline",
    "load_config",
    "run_training",
]
