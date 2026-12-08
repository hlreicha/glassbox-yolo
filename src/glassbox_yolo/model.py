from pathlib import Path
from typing import Optional

from .config import SimplifiedConfig
from .core.logger import log_info
from .core.model import SimplifiedDetectionModel
from .core.utils import apply_state_dict, read_checkpoint, yaml_load
from .weights import pretrained_identifier


def build_model(config: SimplifiedConfig, *, weights: Optional[str] = None) -> SimplifiedDetectionModel:
    """Instantiate the simplified detection model from configuration.

    When a pretrained checkpoint is supplied and carries its own architecture
    spec, that spec is used to build the model. Set config.use_model_config=True
    to force construction from config.model instead.
    """
    weight_source = weights or config.weights
    nc = 1 if config.single_class else config.extra.get("nc")

    state_dict: Optional[dict] = None
    from .engine.export import resolve_model_cfg

    model_reference: str | Path | dict = config.model

    if weight_source:
        identifier = pretrained_identifier(weight_source)
        state_dict, ckpt_yaml = read_checkpoint(weight_source)

        force_config_arch = bool(getattr(config, "use_model_config", False))
        if ckpt_yaml is not None and not force_config_arch:
            if nc is not None:
                ckpt_yaml["number_of_classes"] = nc
            model_reference = ckpt_yaml
            log_info("Using architecture from checkpoint '%s'.", weight_source)
        elif identifier is not None and not force_config_arch:
            # Older official checkpoints do not embed model_yaml. The release
            # identifier specifies the architecture independently of augmentation.
            model_reference = yaml_load(resolve_model_cfg("yolo11.yaml"))
            model_reference["scale"] = identifier.scale
        elif ckpt_yaml is not None and force_config_arch:
            log_info("use_model_config=True, ignoring checkpoint architecture and building from '%s'.", config.model)

    if not isinstance(model_reference, dict):
        model_reference = resolve_model_cfg(model_reference)
    detection_model = SimplifiedDetectionModel(model_reference, number_of_classes=nc)

    if state_dict is not None:
        apply_state_dict(state_dict, detection_model)

    return detection_model
