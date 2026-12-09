import copy
import sys
import types
from pathlib import Path

import pytest
import torch

from glassbox_yolo import GlassboxYOLO, SimplifiedConfig
from glassbox_yolo import config as current_config
from glassbox_yolo.core.model import SimplifiedDetectionModel
from glassbox_yolo.core.utils import load_checkpoint_file, yaml_load
from glassbox_yolo.engine.checkpoint import load_model_from_checkpoint
from glassbox_yolo.model import build_model
from glassbox_yolo.pipeline import SimplifiedYoloPipeline

from .conftest import MODEL_YAML


def test_loads_checkpoint_pickled_under_old_package_name(tmp_path, tiny_config, monkeypatch) -> None:
    legacy = types.ModuleType("simplified_yolo")
    legacy.__path__ = []
    legacy.config = current_config
    monkeypatch.setitem(sys.modules, "simplified_yolo", legacy)
    monkeypatch.setitem(sys.modules, "simplified_yolo.config", current_config)
    path = tmp_path / "legacy.pt"
    monkeypatch.setattr(current_config.SimplifiedConfig, "__module__", "simplified_yolo.config")
    torch.save({"config": tiny_config}, path)
    monkeypatch.undo()

    assert "simplified_yolo" not in sys.modules
    ckpt = load_checkpoint_file(path)
    assert isinstance(ckpt["config"], current_config.SimplifiedConfig)
    assert ckpt["config"].imgsz == 64


def test_load_model_from_checkpoint(tiny_checkpoint) -> None:
    loaded = load_model_from_checkpoint(tiny_checkpoint, device="cpu")
    assert loaded.scale == "n"
    assert loaded.names == {0: "red", 1: "blue"}
    assert loaded.model.nc == 2
    assert not loaded.model.training


def test_scale_is_inferred_when_yaml_default_does_not_fit(tmp_path, tiny_config) -> None:
    cfg = copy.deepcopy(yaml_load(MODEL_YAML))
    cfg["scale"] = "s"
    model = SimplifiedDetectionModel(cfg, number_of_classes=2)
    path = tmp_path / "small.pt"
    torch.save({"model": model.state_dict(), "config": tiny_config, "names": {}}, path)

    loaded = load_model_from_checkpoint(path, device="cpu", use_ema=False)
    assert loaded.scale == "s"
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[key], value)


def _distinct_weight_checkpoint(path: Path, config: SimplifiedConfig, *, include_ema: bool = True) -> str:
    """Write a legacy checkpoint with visibly different raw and EMA tensors."""
    model = SimplifiedDetectionModel(str(MODEL_YAML), number_of_classes=2)
    raw = model.state_dict()
    key = next(iter(dict(model.named_parameters())))
    ema = dict(raw)
    ema[key] = torch.full_like(raw[key], 2.0)
    raw[key] = torch.full_like(raw[key], 1.0)
    payload = {"model": raw, "config": config.model_dump(mode="json")}
    if include_ema:
        payload["ema"] = ema
    torch.save(payload, path)
    return key


@pytest.mark.parametrize("use_ema, expected", [(False, 1.0), (True, 2.0)])
def test_fine_tuning_respects_ema_selection(
    tmp_path: Path,
    tiny_config: SimplifiedConfig,
    monkeypatch: pytest.MonkeyPatch,
    use_ema: bool,
    expected: float,
) -> None:
    """Fine-tuning uses the same raw or EMA weights selected by the detector."""
    path = tmp_path / "distinct.pt"
    key = _distinct_weight_checkpoint(path, tiny_config)
    settings = tiny_config.updated(pretrained=str(path), pretrained_use_ema=use_ema)
    model = build_model(settings)
    assert torch.all(model.state_dict()[key] == expected)

    def check_initial_weights(pipeline: SimplifiedYoloPipeline) -> dict[str, int]:
        assert pipeline.config.pretrained_use_ema is use_ema
        assert torch.all(pipeline.model.state_dict()[key] == expected)
        return {"epochs": 1}

    monkeypatch.setattr(SimplifiedYoloPipeline, "train", check_initial_weights)
    detector = GlassboxYOLO(path, device="cpu", use_ema=use_ema)
    # The detector's selection takes precedence over the supplied training config.
    result = detector.train(settings.updated(pretrained_use_ema=not use_ema))
    assert result.epochs == 1
    assert torch.all(detector._loaded.model.state_dict()[key] == expected)


def test_pretrained_ema_falls_back_to_raw(tmp_path: Path, tiny_config: SimplifiedConfig) -> None:
    path = tmp_path / "raw-only.pt"
    key = _distinct_weight_checkpoint(path, tiny_config, include_ema=False)
    settings = tiny_config.updated(pretrained=str(path))
    assert settings.pretrained_use_ema is True
    assert torch.all(build_model(settings).state_dict()[key] == 1.0)


def test_pipeline_weight_override_respects_ema_selection(tmp_path: Path, tiny_config: SimplifiedConfig) -> None:
    path = tmp_path / "distinct.pt"
    key = _distinct_weight_checkpoint(path, tiny_config)
    pipeline = SimplifiedYoloPipeline(tiny_config.updated(pretrained=str(path)))
    assert torch.all(pipeline.model.state_dict()[key] == 2.0)

    pipeline._apply_overrides({"pretrained_use_ema": False})
    assert torch.all(pipeline.model.state_dict()[key] == 1.0)
