import copy

import pytest
import torch

from glassbox_yolo.core.model import SimplifiedDetectionModel
from glassbox_yolo.core.utils import yaml_load
from glassbox_yolo.model import build_model

from .conftest import MODEL_YAML

# Parameter counts of the official Ultralytics YOLO11 models at nc=80 (unfused).
OFFICIAL_PARAMS = {"n": 2_624_080, "s": 9_458_752}


def build(scale: str, nc: int = 80) -> SimplifiedDetectionModel:
    cfg = copy.deepcopy(yaml_load(MODEL_YAML))
    cfg["scale"] = scale
    return SimplifiedDetectionModel(cfg, number_of_classes=nc)


@pytest.mark.parametrize("scale", sorted(OFFICIAL_PARAMS))
def test_parameter_count_matches_official_yolo11(scale) -> None:
    params = sum(p.numel() for p in build(scale).parameters())
    assert params == OFFICIAL_PARAMS[scale]


@pytest.mark.parametrize(
    ("scale", "expected_params"),
    [("n", 3_157_200), ("s", 11_166_560), ("m", 25_902_640), ("l", 43_691_520), ("x", 68_229_648)],
)
def test_yolov8_detection_presets(tiny_config, scale, expected_params) -> None:
    tiny_config.model = f"yolov8{scale}.yaml"
    tiny_config.extra["nc"] = 80
    model = build_model(tiny_config).eval()
    with torch.inference_mode():
        decoded, _ = model(torch.zeros(1, 3, 64, 64))
    assert sum(p.numel() for p in model.parameters()) == expected_params
    assert decoded.shape == (1, 84, 84)


def test_small_training_config_builds_small_model_from_scratch(tiny_config) -> None:
    tiny_config.model = str(MODEL_YAML.with_name("yolo11s.yaml"))
    tiny_config.extra["nc"] = 80
    assert tiny_config.pretrained is None
    assert tiny_config.resume is False
    model = build_model(tiny_config)
    assert model.yaml["scale"] == "s"
    assert sum(parameter.numel() for parameter in model.parameters()) == OFFICIAL_PARAMS["s"]
    nano_yaml = yaml_load(MODEL_YAML)
    assert nano_yaml["scale"] == "n"
    nano_yaml["scale"] = "s"
    assert model.yaml == nano_yaml


def test_train_mode_returns_one_feature_map_per_stride() -> None:
    model = build("n", nc=4).train()
    outs = model(torch.zeros(2, 3, 64, 64))
    no = 4 + 16 * 4
    assert [tuple(o.shape) for o in outs] == [(2, no, 8, 8), (2, no, 4, 4), (2, no, 2, 2)]


def test_eval_mode_returns_decoded_boxes_and_scores() -> None:
    model = build("n", nc=4).eval()
    decoded, feats = model(torch.zeros(1, 3, 64, 64))
    assert decoded.shape == (1, 4 + 4, 8 * 8 + 4 * 4 + 2 * 2)
    assert len(feats) == 3
    scores = decoded[:, 4:]
    assert scores.min() >= 0 and scores.max() <= 1


def test_default_conv_init_is_not_overridden() -> None:
    # Default init gives std ~0.017 on this layer; Kaiming fan_out would give ~0.042.
    model = build("n")
    assert model.model[5].conv.weight.std() < 0.03
