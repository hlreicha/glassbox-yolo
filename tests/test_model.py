import copy
import math

import pytest
import timm
import torch

from glassbox_yolo.config import load_config
from glassbox_yolo.core import builder
from glassbox_yolo.core.model import SimplifiedDetectionModel
from glassbox_yolo.core.modules.detect import Detect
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


def test_configured_image_size_initializes_main_and_aux_biases(tiny_config) -> None:
    tiny_config.model = str(MODEL_YAML.with_name("yolo11n_auxhead.yaml"))
    tiny_config.imgsz = 320
    model = build_model(tiny_config)
    for head, strides in zip(model.model[-2:], ([8, 16, 32], [4, 8, 16]), strict=True):
        for branch, stride in zip(head.class_conv, strides, strict=True):
            bias = branch[-1].bias
            expected = math.log(5 / model.nc / (320 / stride) ** 2)
            torch.testing.assert_close(bias, torch.full_like(bias, expected))


def test_mixed_main_and_aux_sources_use_matching_channels_and_tensors() -> None:
    cfg = {
        "scale": "n",
        "number_of_classes": 80,
        "model": {
            "backbone": [{"Conv": {"from_idx": -1, "num_of_repeats": 1, "args": [8, 1]}}],
            "aux": [
                {"Conv": {"from_idx": 0, "is_aux": True, "num_of_repeats": 1, "args": [16, 1]}},
                {"Concat": {"from_idx": -1, "from_aux_idx": -1, "is_aux": True, "num_of_repeats": 1, "args": [1]}},
                {"Conv": {"from_idx": [], "from_aux_idx": 2, "is_aux": True, "num_of_repeats": 1, "args": [32, 1]}},
                {"Detect": {"from_idx": [0], "from_aux_idx": [1, -1], "is_aux": True, "num_of_repeats": 1, "args": []}},
            ],
        },
    }
    model = SimplifiedDetectionModel(cfg).train()
    main, aux = model(torch.rand(2, 3, 8, 8))
    assert main.shape == (2, 8, 8, 8)
    assert [t.shape for t in aux] == [(2, 144, 8, 8)] * 3
    assert model.save == [0, 1, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Aux activation checkpointing is CUDA-only")
def test_aux_checkpoint_preserves_gradients_and_batchnorm() -> None:
    eager = Detect(4, [16, 32], strides=[4, 8]).cuda().train()
    aux = copy.deepcopy(eager)
    aux.is_aux = True
    features = [torch.randn(2, 16, 32, 32, device="cuda"), torch.randn(2, 32, 16, 16, device="cuda")]
    results = []
    for head in (eager, aux):
        inputs = [x.detach().requires_grad_() for x in features]
        with torch.autocast("cuda"):
            outputs = head(inputs.copy())
            loss = sum(out.float().square().mean() for out in outputs)
        loss.backward()
        results.append(
            (
                [out.detach() for out in outputs],
                [x.grad for x in inputs],
                [p.grad for p in head.parameters()],
                list(head.buffers()),
            )
        )
    torch.testing.assert_close(results[1], results[0])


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


def test_mobilenet_stages_share_one_backbone_and_preserve_routing(monkeypatch):
    loads = []

    def load_backbone(in_channels):
        loads.append(in_channels)
        return timm.create_model("mobilenetv4_hybrid_medium", pretrained=False, in_chans=in_channels)

    monkeypatch.setattr(builder, "load_mobilenetv4_backbone", load_backbone)
    stages = [{f"MobileNetv4Stage{i}": {"from_idx": -1, "num_of_repeats": 1, "args": []}} for i in (1, 2, 3)]
    head = [{"Conv": {"from_idx": 1, "num_of_repeats": 1, "args": [32, 1]}}]
    layers, save = builder.parse_model({"model": {"backbone": stages, "head": head}}, 3)

    assert loads == [3]
    assert save == [1]
    layers.eval()
    with torch.no_grad():
        p3 = layers[0](torch.zeros(1, 3, 64, 64))
        p4 = layers[1](p3)
        p5 = layers[2](p4)
        assert [tuple(t.shape[1:]) for t in (p3, p4, p5)] == [(80, 8, 8), (160, 4, 4), (256, 2, 2)]
        assert layers[3](p4).shape == (1, 32, 4, 4)


@pytest.mark.parametrize(
    ("variant", "weights"),
    [
        ("conv_small", "mobilenetv4_conv_small.e2400_r224_in1k"),
        ("conv_medium", "mobilenetv4_conv_medium.e500_r224_in1k"),
    ],
)
def test_mobilenet_conv_training_preset(monkeypatch, variant, weights):
    create_model = timm.create_model
    calls = []

    def create_offline(name, *, pretrained, in_chans):
        calls.append((name, pretrained, in_chans))
        return create_model(name, pretrained=False, in_chans=in_chans)

    monkeypatch.setattr(timm, "create_model", create_offline)
    model = build_model(load_config(f"train_configs/mobilenetv4_{variant}_coco.json")).train()
    outputs = model(torch.zeros(2, 3, 64, 64))
    assert calls == [(weights, True, 3)]
    assert [tuple(t.shape) for t in outputs] == [(2, 144, 8, 8), (2, 144, 4, 4), (2, 144, 2, 2)]
