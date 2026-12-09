"""Public, file-output-free detector interface for applications and libraries."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .config import SimplifiedConfig, load_config
from .engine.checkpoint import LoadedModel, load_model_from_checkpoint
from .engine.predictor import Predictor
from .weights import resolve_weights

ImageInput = str | Path | np.ndarray | torch.Tensor | Image.Image


class InferenceConfig(BaseModel):
    """Validated options for inference on one or more images."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    imgsz: int | None = Field(default=None, gt=0, multiple_of=32)
    conf: float = Field(default=0.25, ge=0, le=1)
    iou: float = Field(default=0.45, ge=0, le=1)
    max_det: int = Field(default=300, gt=0)
    batch_size: int = Field(default=8, gt=0)


@dataclass(frozen=True, slots=True)
class Detection:
    """A single object in original-image pixel coordinates (xyxy)."""

    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Immutable detections and original image dimensions (height, width)."""

    image_shape: tuple[int, int]
    detections: tuple[Detection, ...]


class TrainingResult(BaseModel):
    """Summary of a completed fine-tuning run."""

    model_config = ConfigDict(frozen=True, extra="allow")
    epochs: int | None = None
    train_loss: float | None = None
    val_loss: float | None = None
    best_model: Path | None = None
    last_model: Path | None = None


def as_bgr_image(source: ImageInput) -> np.ndarray:
    """Convert a path, PIL RGB, HWC BGR array or CHW RGB tensor to uint8 BGR.

    Tensor inputs may be uint8 in [0, 255] or floating point in [0, 1].
    NumPy arrays must be uint8 with three BGR channels.
    """
    if isinstance(source, (str, Path)):
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError(f"Could not read image: {source}")
    elif isinstance(source, Image.Image):
        image = np.asarray(source.convert("RGB"))[:, :, ::-1]
    elif isinstance(source, torch.Tensor):
        if source.ndim != 3 or source.shape[0] != 3 or source.numel() == 0:
            raise ValueError("Expected a CHW RGB tensor with three channels.")
        tensor = source.detach().cpu()
        if tensor.is_floating_point():
            if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
                raise ValueError("Floating point images must contain finite values in [0, 1].")
            tensor = (tensor.float() * 255).round().to(torch.uint8)
        elif tensor.dtype != torch.uint8:
            raise ValueError("Integer image tensors must have dtype uint8.")
        image = tensor.permute(1, 2, 0).numpy()[:, :, ::-1]
    elif isinstance(source, np.ndarray):
        image = source
    else:
        raise TypeError(f"Unsupported image type: {type(source).__name__}")
    if image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
        raise ValueError("Expected a nonempty HWC uint8 image with three BGR channels.")
    return np.ascontiguousarray(image)


class GlassboxYOLO:
    """Load a detector once and use it for prediction, validation or fine-tuning."""

    def __init__(self, weights: str | Path, *, device: str = "auto", use_ema: bool = True) -> None:
        self.checkpoint = resolve_weights(weights).resolve()
        self.device = device
        self.use_ema = use_ema
        self._loaded: LoadedModel = load_model_from_checkpoint(self.checkpoint, device=device, use_ema=use_ema)

    @classmethod
    def from_pretrained(cls, weights: str | Path, *, device: str = "auto", use_ema: bool = True) -> "GlassboxYOLO":
        """Load an official model identifier or local trainer checkpoint."""
        return cls(weights, device=device, use_ema=use_ema)

    @property
    def names(self) -> dict[int, str]:
        """Return a copy of the checkpoint class mapping."""
        return dict(self._loaded.names)

    def create_predictor(self, options: InferenceConfig | None = None) -> Predictor:
        """Create a reusable low-level predictor sharing the loaded detector."""
        options = options or InferenceConfig()
        return Predictor(
            self._loaded.model,
            imgsz=options.imgsz or self._loaded.config.imgsz,
            conf=options.conf,
            iou=options.iou,
            max_det=options.max_det,
        )

    def predict(
        self, source: ImageInput | Sequence[ImageInput], *, options: InferenceConfig | None = None
    ) -> list[DetectionResult]:
        """Return one result per image, in input order, without writing files.

        Accepts individual images, sequences, BCHW tensors or BHWC NumPy arrays.
        Batches are bounded by options.batch_size.
        """
        options = options or InferenceConfig()
        if isinstance(source, (np.ndarray, torch.Tensor)) and source.ndim == 4:
            sources = list(source)
        elif isinstance(source, Sequence) and not isinstance(source, (str, Path)):
            sources = list(source)
        else:
            sources = [source]
        predictor = self.create_predictor(options)
        results = []
        for offset in range(0, len(sources), options.batch_size):
            images = [as_bgr_image(item) for item in sources[offset : offset + options.batch_size]]
            for image, rows in zip(images, predictor.predict_batch(images), strict=True):
                detections = tuple(
                    Detection(
                        (float(x1), float(y1), float(x2), float(y2)),
                        float(conf),
                        int(cls),
                        self._loaded.names.get(int(cls), str(int(cls))),
                    )
                    for x1, y1, x2, y2, conf, cls in rows
                )
                results.append(DetectionResult((image.shape[0], image.shape[1]), detections))
        return results

    def train(self, config: SimplifiedConfig | str | Path | Mapping[str, Any]) -> TrainingResult:
        """Fine-tune from this checkpoint in a separate training run.

        The raw/EMA weight selection from this detector is preserved.
        The currently loaded inference model is not mutated. Load the returned
        best_model checkpoint to use the newly trained detector.
        """
        from .pipeline import SimplifiedYoloPipeline

        settings = config if isinstance(config, SimplifiedConfig) else load_config(config)
        settings = settings.updated(
            pretrained=str(self.checkpoint), pretrained_use_ema=self.use_ema, device=self.device
        )
        pipeline = SimplifiedYoloPipeline(settings)
        metrics = pipeline.train() or {}
        return TrainingResult.model_validate(metrics)

    def validate(self, data: str | Path | None = None, *, batch: int = 32, workers: int = 4) -> dict[str, float]:
        """Evaluate the loaded checkpoint using the validation dataset split."""
        from .val import validate_loaded_model

        return validate_loaded_model(self._loaded, data, batch=batch, device=self.device, workers=workers)

    def export(self, *, format: str = "onnx", output: str | Path | None = None, **options: Any) -> Path:
        """Export the checkpoint to ONNX without mutating the inference model."""
        from .engine.export import export_onnx

        if format != "onnx":
            raise ValueError("Only ONNX export is supported.")
        options.setdefault("use_ema", self.use_ema)
        return export_onnx(self.checkpoint, output=output, **options)
