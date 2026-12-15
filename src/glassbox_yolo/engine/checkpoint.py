from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..config import SimplifiedConfig
from ..core.logger import log_info
from ..core.model import SimplifiedDetectionModel
from ..core.utils import load_checkpoint_file, yaml_load
from ..weights import resolve_weights
from .export import resolve_model_cfg


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """A restored inference model and its checkpoint metadata."""

    model: SimplifiedDetectionModel
    config: SimplifiedConfig
    names: dict[int, str]
    scale: str | None
    weights_key: str = "model"


def resolve_device(preference: str) -> torch.device:
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def _matches(model: torch.nn.Module, state_dict: dict[str, torch.Tensor], *, export: bool) -> bool:
    own = model.state_dict()
    keys_fit = own.keys() <= state_dict.keys() if export else own.keys() == state_dict.keys()
    return keys_fit and all(value.shape == state_dict[key].shape for key, value in own.items())


def load_model_from_checkpoint(
    weights: str | Path,
    device: str = "cpu",
    use_ema: bool = True,
    model_cfg: str | Path | None = None,
    export: bool = False,
) -> LoadedModel:
    """Rebuild a trained model from a trainer checkpoint.

    New checkpoints embed the architecture. For older checkpoints, try the
    configured scale first, followed by other scales until the weights fit.
    """
    ckpt = load_checkpoint_file(resolve_weights(weights))
    return restore_checkpoint_model(
        ckpt, source=str(weights), device=device, use_ema=use_ema, model_cfg=model_cfg, export=export
    )


def restore_checkpoint_model(
    ckpt: Any,
    *,
    source: str,
    device: str = "cpu",
    use_ema: bool = True,
    model_cfg: str | Path | None = None,
    export: bool = False,
) -> LoadedModel:
    """Reconstruct a detector from an already deserialized trainer checkpoint."""
    if not isinstance(ckpt, dict) or "config" not in ckpt:
        raise ValueError(f"{source} was not written by this repo's trainer (no 'config' entry)")
    config = ckpt["config"]
    key = "ema" if use_ema and ckpt.get("ema") is not None else "model"
    state_dict = ckpt[key]

    if model_cfg is None and isinstance(ckpt.get("model_yaml"), dict):
        cfg = ckpt["model_yaml"]
        cfg_path = "checkpoint model_yaml"
    else:
        cfg_path = resolve_model_cfg(model_cfg or config.model)
        cfg = yaml_load(cfg_path)
    nc = 1 if config.single_class else config.extra.get("nc")

    preferred = cfg.get("scale")
    scales = [preferred] + [s for s in (cfg.get("scales") or {}) if s != preferred]
    for scale in scales:
        trial = deepcopy(cfg)
        if scale is not None:
            trial["scale"] = scale
        model = SimplifiedDetectionModel(trial, number_of_classes=nc, img_size=config.imgsz, export=export)
        if _matches(model, state_dict, export=export):
            break
    else:
        raise ValueError(f"Weights in {source} do not fit any scale of {cfg_path} (tried {scales})")
    if scale != preferred:
        log_info("Checkpoint matches scale '%s' of %s (yaml default is '%s')", scale, cfg_path, preferred)

    with torch.no_grad():
        for name, dest in model.state_dict().items():
            src = state_dict[name]
            if dest.shape != src.shape:
                raise ValueError(f"{name}: model expects {dest.shape}, checkpoint has {src.shape}")
            dest.copy_(src)
    model.nc = model.number_of_classes
    raw_names = ckpt.get("names") or {}
    names = {int(k): str(v) for k, v in (raw_names.items() if isinstance(raw_names, dict) else enumerate(raw_names))}
    names = {i: names.get(i, str(i)) for i in range(model.nc)}
    model.names = names
    model.to(resolve_device(device)).float().eval()
    return LoadedModel(model=model, config=config, names=names, scale=scale, weights_key=key)


def resolve_resume_checkpoint(config: SimplifiedConfig) -> Path | None:
    """Resolve the requested resume checkpoint without creating run directories."""
    if not config.resume:
        return None
    path = (
        Path(config.resume)
        if isinstance(config.resume, str)
        else (Path(config.project or "runs") / (config.name or "exp") / "train" / "weights" / "last.pt")
    )
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path
