import json
from collections.abc import Iterable, Mapping
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .core.utils import WeightLoadingPolicy


class OptimizerName(str, Enum):
    """Supported training optimizers."""

    SGD = "sgd"
    ADAM = "adam"
    ADAMW = "adamw"


class LossConfig(BaseModel):
    """Validated detection-loss options formerly read directly from extra."""

    model_config = ConfigDict(extra="ignore", frozen=True)
    reg_max: int = Field(default=16, gt=0)
    strides: tuple[int, ...] = (8, 16, 32)
    box_gain: float = Field(default=0.05, ge=0)
    cls_gain: float = Field(default=0.5, ge=0)
    dfl_gain: float = Field(default=1.0, ge=0)
    topk: int = Field(default=10, gt=0)
    expand_small_boxes: bool = False


class SimplifiedConfig(BaseModel):
    """Unified configuration for simplified YOLO training."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        use_enum_values=True,
        validate_by_name=True,
        serialize_by_alias=True,
    )

    model: str
    data: str
    epochs: int = Field(default=100, gt=0)
    batch_size: int = Field(default=16, gt=0)
    imgsz: int = Field(default=640, gt=0)
    workers: int = Field(default=8, ge=0)
    device: str = "auto"
    project: str | None = None
    name: str | None = None
    patience: int | None = Field(default=50, ge=0)
    # resume: True -> auto-detect last.pt in save_dir; str -> explicit checkpoint path; False -> fresh start.
    resume: bool | str = False
    validation_enabled: bool = Field(default=True, alias="validate")
    save: bool = True
    pretrained: str | None = None
    pretrained_use_ema: bool = True  # Select initial weights independently of training EMA.
    # When a pretrained checkpoint carries its own architecture spec, that spec
    # is used by default. Set this True to build from `model` (config yaml) instead.
    use_model_config: bool = False
    weight_loading_policy: WeightLoadingPolicy = Field(default=WeightLoadingPolicy.TRANSFER, validate_default=True)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    lr0: float | None = None
    lrf: float | None = None
    cos_lr: bool = False
    weight_decay: float | None = 5e-4
    momentum: float = 0.937
    optimizer: OptimizerName | None = None
    multi_scale: bool = False
    freeze: int = Field(default=0, ge=0)
    accumulate: int = Field(default=1, gt=0)
    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    aux_lambda: float = Field(default=0.25, ge=0, allow_inf_nan=False)
    reference_batch_size: int = Field(default=64, gt=0)
    verbose: bool = True

    # EMA parameters
    do_ema: bool = True
    ema_decay: float = Field(default=0.9999, ge=0, le=1)
    ema_tau: float = Field(default=2000.0, gt=0)

    # Augmentation parameters
    mosaic: float = Field(default=1.0, ge=0, le=1)
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    flipud: float = Field(default=0.0, ge=0, le=1)
    fliplr: float = Field(default=0.5, ge=0, le=1)
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0
    rect: bool = False
    val_rect: bool = True
    do_letterbox: bool = True
    close_mosaic: int = Field(default=10, ge=0)
    erasing: float = Field(default=0.0, ge=0, le=1)

    # Dataset filtering
    classes_to_ignore: list[int] | None = None
    single_class: bool = False

    # onnx params
    do_openvino: bool = False
    do_int8: bool = False
    metric_target: str | None = "cpu"
    target: str | None = "CPU"
    preset: str = "performance"
    conf_threshold: float = Field(default=0.4, ge=0, le=1)
    iou_threshold: float = Field(default=0.001, ge=0, le=1)
    ds_batch: int = Field(default=12, gt=0)
    export_onnx: bool = True
    export_opset: int = Field(default=12, gt=0)
    export_dynamic: bool = False
    export_simplify: bool = False
    export_ema: bool = False

    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def loss_config(self) -> LossConfig:
        """Validate loss parameters while retaining the public extra mapping."""
        return LossConfig.model_validate(self.extra)

    @property
    def aux_loss_config(self) -> LossConfig:
        """Inherit main loss settings, with separate strides and optional overrides."""
        overrides = self.extra.get("aux_loss", {})
        if not isinstance(overrides, Mapping):
            raise ValueError("extra.aux_loss must be a mapping of loss options")
        return LossConfig.model_validate({**self.loss_config.model_dump(), "strides": (4, 8, 16), **overrides})

    @field_validator("optimizer", mode="before")
    @classmethod
    def normalize_optimizer(cls, value: str | None) -> str | None:
        """Accept optimizer names case-insensitively."""
        return value.lower() if isinstance(value, str) else value

    def updated(self, **changes: Any) -> "SimplifiedConfig":
        """Return a validated copy with the supplied field overrides."""
        if "validation_enabled" in changes:
            changes["validate"] = changes.pop("validation_enabled")
        return type(self).model_validate({**self.model_dump(), **changes})

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore both legacy dataclass and current Pydantic checkpoints."""
        if "__pydantic_fields_set__" in state:
            super().__setstate__(state)
        else:
            # The former dataclass allowed transient attributes such as nc.
            values = {key: value for key, value in state.items() if key in type(self).model_fields or key == "validate"}
            restored = type(self).model_validate(values)
            super().__setstate__(restored.__getstate__())

    @property
    def validate(self) -> bool:
        """Backward-compatible access to the validation setting."""
        return self.validation_enabled

    @validate.setter
    def validate(self, value: bool) -> None:
        self.validation_enabled = value

    @property
    def weights(self) -> str | None:
        """Return the initial weights path if provided."""
        return self.pretrained

    def get_augmentation_hyp(self) -> dict[str, float | bool]:
        """Get augmentation hyperparameters as a dictionary."""
        return {
            "mosaic": self.mosaic,
            "do_letterbox": self.do_letterbox,
            "rect": self.rect,
            "hsv_h": self.hsv_h,
            "hsv_s": self.hsv_s,
            "hsv_v": self.hsv_v,
            "flipud": self.flipud,
            "fliplr": self.fliplr,
            "degrees": self.degrees,
            "translate": self.translate,
            "scale": self.scale,
            "shear": self.shear,
            "perspective": self.perspective,
            "erasing": self.erasing,
        }

    def to_train_kwargs(self) -> dict[str, Any]:
        """Convert the configuration to keyword arguments accepted by ``YOLO.train``."""
        kwargs: dict[str, Any] = {
            "data": self.data,
            "epochs": self.epochs,
            "batch": self.batch_size,
            "imgsz": self.imgsz,
            "workers": self.workers,
            "device": self.device,
            "resume": self.resume,
            "multi_scale": self.multi_scale,
            "project": self.project,
            "name": self.name,
            "patience": self.patience,
            "save": self.save,
            "seed": self.seed,
            "lr0": self.lr0,
            "lrf": self.lrf,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer,
            "freeze": self.freeze,
            "accumulate": self.accumulate,
            "warmup_epochs": self.warmup_epochs,
            "verbose": self.verbose,
        }
        # remove ``None`` entries to keep the call clean
        return {k: v for k, v in {**kwargs, **self.extra}.items() if v is not None}

    def to_val_kwargs(self) -> dict[str, Any]:
        """Subset of arguments for ``YOLO.val``."""
        return {
            "data": self.data,
            "imgsz": self.imgsz,
            "batch": self.batch_size,
            "device": self.device,
            "workers": self.workers,
        }


def load_config(source: str | Path | Mapping[str, Any]) -> SimplifiedConfig:
    """Load configuration from disk or dictionary.

    The loader accepts either a path to a JSON file or an in-memory mapping.
    Training configs must be JSON format. Dataset definitions (referenced in 'data' field)
    can still be YAML format per YOLO standard.
    Nested sections with ``model`` and ``training`` keys are normalised into the flat
    ``SimplifiedConfig`` schema to keep the runtime lightweight.
    """

    raw = _load_raw(source)
    flat = _normalise(raw)
    return SimplifiedConfig.model_validate(flat)


def _load_raw(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, Mapping):
        return dict(source)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file '{path}' not found.")

    # Training configs must be JSON only
    if path.suffix != ".json":
        raise ValueError(
            f"Training config must be JSON format, got '{path.suffix}'. "
            f"Please use a .json file for training configuration. "
            f"(Dataset YAML files referenced in the 'data' field are still supported.)"
        )

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _normalise(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten hierarchical config dictionaries into ``SimplifiedConfig`` kwargs."""

    def pop(keys: Iterable[str], default: Any = None) -> Any:
        for key in keys:
            if key in raw_local:
                return raw_local.pop(key)
        return default

    raw_local = dict(raw)

    model_section = raw_local.pop("model", None)
    data_section = raw_local.pop("data", None)
    train_section = raw_local.pop("train", None)
    training_section = raw_local.pop("training", None)

    model_path: str | None = None
    weights_path: str | None = None

    if isinstance(model_section, Mapping):
        model_path = model_section.get("config") or model_section.get("path") or model_section.get("architecture")
        weights_path = model_section.get("weights") or model_section.get("checkpoint")
    elif isinstance(model_section, str):
        model_path = model_section

    if not model_path:
        model_path = pop(["model", "architecture", "config", "cfg"], None)

    if isinstance(data_section, Mapping):
        data_path = data_section.get("config") or data_section.get("path") or data_section.get("yaml")
    elif isinstance(data_section, str):
        data_path = data_section
    else:
        data_path = pop(["data", "dataset"], None)

    if not model_path or not data_path:
        missing = [name for name, value in (("model", model_path), ("data", data_path)) if not value]
        raise KeyError(f"Missing required config keys: {', '.join(missing)}")

    merged = {
        "model": str(model_path),
        "data": str(data_path),
        **(_select_numeric(train_section) if isinstance(train_section, Mapping) else {}),
        **(_select_numeric(training_section) if isinstance(training_section, Mapping) else {}),
        **raw_local,
    }

    if weights_path is None:
        weights_path = merged.pop("weights", None) or merged.pop("checkpoint", None)
    else:
        # ensure we keep a reference to original weights key for backward compatibility
        merged.pop("weights", None)

    merged.setdefault("pretrained", weights_path)

    # rename possible aliases
    if "batch" in merged:
        merged.setdefault("batch_size", merged.pop("batch"))
    if "img_size" in merged:
        merged.setdefault("imgsz", merged.pop("img_size"))

    merged.setdefault("extra", {})

    return merged


def _select_numeric(section: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {
        "epochs",
        "batch",
        "batch_size",
        "imgsz",
        "workers",
        "device",
        "patience",
        "resume",
        "validate",
        "save",
        "pretrained",
        "pretrained_use_ema",
        "weights",
        "use_model_config",
        "weight_loading_policy",
        "seed",
        "lr0",
        "lrf",
        "weight_decay",
        "optimizer",
        "multi_scale",
        "freeze",
        "accumulate",
        "warmup_epochs",
        "warmup_momentum",
        "warmup_bias_lr",
        "aux_lambda",
        "reference_batch_size",
        "name",
        "project",
        "verbose",
    }
    return {k: v for k, v in section.items() if k in allowed}
