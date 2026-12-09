import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import yaml

from .logger import log_info


def yaml_load(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file from disk."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def make_divisible(v: float, divisor: int) -> int:
    """Return the nearest value that is divisible by ``divisor``."""
    return int(math.ceil(v / divisor) * divisor)


def initialize_weights(module: nn.Module) -> None:
    """Keep PyTorch default conv/linear init and set BatchNorm eps/momentum."""
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eps = 1e-3
            m.momentum = 0.03


def intersect_dicts(source: Mapping[str, Any], target: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the subset of source entries whose keys and shapes match target.
    Entries with mismatched shapes are dropped so the model keeps its init values.
    """
    result: Dict[str, Any] = {}
    skipped_shape = 0
    for k, v in source.items():
        if k not in target:
            continue
        if not (isinstance(v, torch.Tensor) and isinstance(target[k], torch.Tensor)):
            continue
        if v.shape == target[k].shape:
            result[k] = v
        else:
            skipped_shape += 1
    if skipped_shape:
        log_info("Skipping %d weight entries due to shape mismatch", skipped_shape)
    return result


def load_checkpoint_file(path: str | Path, *, trusted: bool = False) -> Any:
    """Load tensor checkpoints safely, including known legacy config classes.

    Arbitrary pickled objects require explicit trust. Never enable ``trusted``
    for a checkpoint of unknown provenance.
    """
    from ..config import OptimizerName, SimplifiedConfig

    aliases = [
        SimplifiedConfig,
        WeightLoadingPolicy,
        OptimizerName,
        (SimplifiedConfig, "yolo.config.SimplifiedConfig"),
        (SimplifiedConfig, "simplified_yolo.config.SimplifiedConfig"),
    ]
    if trusted:
        import sys
        import types

        from .. import config as current_config

        for name in ("yolo", "simplified_yolo"):
            if name not in sys.modules:
                legacy = types.ModuleType(name)
                legacy.__path__ = []
                legacy.config = current_config
                sys.modules[name] = legacy
                sys.modules[f"{name}.config"] = current_config
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)  # noqa: S614
    else:
        with torch.serialization.safe_globals(aliases):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("config"), dict):
        checkpoint["config"] = SimplifiedConfig.model_validate(checkpoint["config"])
    elif isinstance(checkpoint, dict) and isinstance(checkpoint.get("config"), SimplifiedConfig):
        checkpoint["config"] = SimplifiedConfig.model_validate(checkpoint["config"].model_dump())
    return checkpoint


def read_checkpoint(
    path: str | Path, *, trusted: bool = False, infer_architecture: bool = False, use_ema: bool = True
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Load a checkpoint file and return (state_dict, model_yaml).

    Handles Ultralytics-style .pt files that pickle an nn.Module under 'ema' or
    'model', Trainer-style dicts with a 'model' state_dict entry, and plain
    state_dict files. model_yaml is None when the checkpoint does not carry an
    architecture spec. EMA is preferred when available unless use_ema is False.
    """
    from ..weights import resolve_weights

    ckpt = load_checkpoint_file(resolve_weights(path), trusted=trusted)

    entry = ckpt
    if isinstance(ckpt, dict) and ("model" in ckpt or "ema" in ckpt):
        entry = ckpt.get("ema") if use_ema else None
        if entry is None:
            entry = ckpt.get("model")
        if entry is None:
            raise ValueError(f"Checkpoint {path} does not contain the requested model weights.")

    model_yaml = ckpt.get("model_yaml") if isinstance(ckpt, dict) else None
    if model_yaml is None:
        model_yaml = getattr(entry, "yaml", None)
    if not isinstance(model_yaml, dict):
        model_yaml = None

    state_dict = entry if isinstance(entry, dict) else entry.state_dict()
    if infer_architecture and model_yaml is None and isinstance(ckpt, dict) and "config" in ckpt:
        from ..engine.checkpoint import restore_checkpoint_model

        model_yaml = restore_checkpoint_model(ckpt, source=str(path), use_ema=use_ema).model.yaml
    return state_dict, model_yaml


class WeightLoadingPolicy(str, Enum):
    """Control which mismatched checkpoint entries may be skipped."""

    STRICT = "strict"
    TRANSFER = "transfer"
    PARTIAL = "partial"


@dataclass(frozen=True, slots=True)
class WeightLoadReport:
    """Names of copied, missing, unexpected and incompatible tensors."""

    loaded: tuple[str, ...]
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    incompatible: tuple[str, ...]


def apply_state_dict(
    state_dict: Mapping[str, Any],
    module: nn.Module,
    *,
    policy: WeightLoadingPolicy = WeightLoadingPolicy.STRICT,
) -> WeightLoadReport:
    """Validate tensor compatibility before modifying a model.

    Transfer allows mismatches only in the detection classification branch.
    Partial loading is an explicit opt-in for custom architectures.
    """
    policy = WeightLoadingPolicy(policy)
    target = module.state_dict()
    common = set(state_dict) & set(target)
    compatible = {
        key: state_dict[key]
        for key in common
        if isinstance(state_dict[key], torch.Tensor) and state_dict[key].shape == target[key].shape
    }
    report = WeightLoadReport(
        loaded=tuple(sorted(compatible)),
        missing=tuple(sorted(set(target) - set(state_dict))),
        unexpected=tuple(sorted(set(state_dict) - set(target))),
        incompatible=tuple(sorted(common - set(compatible))),
    )
    unmatched = (*report.missing, *report.unexpected, *report.incompatible)
    from .modules.detect import Detect

    class_prefixes = tuple(
        f"{name + '.' if name else ''}class_conv."
        for name, child in module.named_modules()
        if isinstance(child, Detect)
    )
    if policy == WeightLoadingPolicy.STRICT:
        invalid = unmatched
    elif policy == WeightLoadingPolicy.TRANSFER:
        # A missing or unexpected tensor is not a class-count shape mismatch.
        invalid = (
            *report.missing,
            *report.unexpected,
            *(key for key in report.incompatible if not key.startswith(class_prefixes)),
        )
    else:
        invalid = ()
    if invalid or not report.loaded:
        raise ValueError(
            f"Checkpoint does not match model ({policy.value}): {len(invalid)} unmatched entries; "
            f"examples: {invalid[:5]}; {len(report.loaded)} compatible entries"
        )
    if unmatched:
        log_info(
            "Weight loading (%s): %d loaded, %d missing, %d unexpected, %d incompatible",
            policy.value,
            len(report.loaded),
            len(report.missing),
            len(report.unexpected),
            len(report.incompatible),
        )
    module.load_state_dict(compatible, strict=policy == WeightLoadingPolicy.STRICT)
    return report


def load_weights(
    path: str | Path,
    module: nn.Module,
    *,
    policy: WeightLoadingPolicy = WeightLoadingPolicy.STRICT,
    use_ema: bool = True,
) -> WeightLoadReport:
    """Load a checkpoint using the selected compatibility policy."""
    state_dict, _ = read_checkpoint(path, use_ema=use_ema)
    return apply_state_dict(state_dict, module, policy=policy)


def count_parameters(module: nn.Module) -> int:
    """Count the total number of trainable parameters in a module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def ensure_list(value: Any) -> Iterable[Any]:
    if isinstance(value, (list, tuple)):
        return value
    return [value]


def fuse_conv_and_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fuse convolution and batch normalization layers into a single convolution."""
    new_conv = (
        nn.Conv2d(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
        )
        .requires_grad_(False)
        .to(conv.weight.device)
    )
    conv_reshaped = conv.weight.view(conv.out_channels, -1)
    scales = bn.weight.div(torch.sqrt(bn.running_var + bn.eps))
    new_conv.weight.copy_((conv_reshaped * scales[:, None]).view(conv.weight.shape))
    b_conv = torch.zeros(conv.out_channels, device=conv.weight.device) if conv.bias is None else conv.bias
    new_conv.bias.copy_(scales * (b_conv - bn.running_mean) + bn.bias)

    return new_conv


def fuse_deconv_and_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fuse dw_convolution and batch normalization layers into a single convolution."""
    new_conv = (
        nn.ConvTranspose2d(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
        )
        .requires_grad_(False)
        .to(conv.weight.device)
    )

    conv_reshaped = conv.weight.view(conv.out_channels, -1)
    scales = bn.weight.div(torch.sqrt(bn.running_var + bn.eps))
    new_conv.weight.copy_((conv_reshaped * scales[:, None]).view(conv.weight.shape))
    b_conv = torch.zeros(conv.out_channels, device=conv.weight.device) if conv.bias is None else conv.bias
    new_conv.bias.copy_(scales * (b_conv - bn.running_mean) + bn.bias)

    return new_conv
