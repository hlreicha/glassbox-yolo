from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .config import SimplifiedConfig, load_config
from .core.utils import WeightLoadingPolicy
from .engine.trainer import Trainer
from .model import build_model
from .weights import pretrained_identifier


class SimplifiedYoloPipeline:
    """Co-ordinates configuration, model creation, training and validation."""

    def __init__(self, config: SimplifiedConfig) -> None:
        self.config = config
        self.model = build_model(config)
        self._trainer: Optional[Trainer] = None

    def load_weights(self, weights_path: str | Path) -> None:
        """Load weights into the underlying YOLO model."""
        self.model.load(weights_path, use_ema=self.config.pretrained_use_ema)

    def train(self, **extra_kwargs: Any) -> Dict[str, Any] | None:
        """Train the model with optional runtime overrides."""
        if extra_kwargs:
            self._apply_overrides(extra_kwargs)
        trainer = self._ensure_trainer()
        return trainer.fit()

    def validate(self, **extra_kwargs: Any) -> Dict[str, Any] | None:
        """Validate the model if validation is enabled."""
        if not self.config.validate and "data" not in extra_kwargs:
            return None
        if extra_kwargs:
            self._apply_overrides(extra_kwargs)
        trainer = self._ensure_trainer()
        return trainer.validate()[1]

    def train_and_validate(self) -> Dict[str, Any] | None:
        """Train followed by validation when configured."""
        metrics = self.train()
        if self.config.validate:
            return self.validate()
        return metrics

    def _ensure_trainer(self) -> Trainer:
        if self._trainer is None:
            self._trainer = Trainer(self.model, self.config)
        return self._trainer

    def _apply_overrides(self, overrides: Mapping[str, Any]) -> None:
        aliases = {
            "epoch": "epochs",
            "batch": "batch_size",
            "img_size": "imgsz",
            "weights": "pretrained",
            "validate": "validation_enabled",
        }
        changes: dict[str, Any] = {}
        extra = dict(self.config.extra)
        for key, value in overrides.items():
            field = aliases.get(key, key)
            if field == "validation_enabled":
                field = "validate"
            if field == "extra":
                extra.update(value)
            elif field in type(self.config).model_fields or field == "validate":
                changes[field] = value
            else:
                extra[field] = value
        config = self.config.updated(**changes, extra=extra)
        if {"pretrained", "pretrained_use_ema"} & changes.keys() and config.pretrained:
            if pretrained_identifier(config.pretrained) is not None:
                self.model = build_model(config)
            else:
                self.model.load(
                    config.pretrained,
                    policy=WeightLoadingPolicy(config.weight_loading_policy),
                    use_ema=config.pretrained_use_ema,
                )
        self.config = config
        self._trainer = None


def run_training(
    config_source: str | Path | Mapping[str, Any],
    *,
    overrides: Optional[Mapping[str, Any]] = None,
    validate: Optional[bool] = None,
) -> Dict[str, Any] | None:
    """Entry-point convenience wrapper used by CLI and scripts."""
    base_config = load_config(config_source)
    if overrides:
        config_dict = base_config.model_dump()
        merged = {**config_dict, **dict(overrides)}
        if "extra" in overrides and isinstance(overrides["extra"], Mapping):
            merged_extra = {**config_dict.get("extra", {}), **overrides["extra"]}
            merged["extra"] = merged_extra
        valid_kwargs = {k: v for k, v in merged.items() if k in config_dict}
        base_config = base_config.updated(**valid_kwargs)
    if validate is not None:
        base_config = base_config.updated(validate=validate)

    pipeline = SimplifiedYoloPipeline(base_config)
    return pipeline.train()
