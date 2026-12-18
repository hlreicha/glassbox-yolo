"""Regression tests for configuration validation and the Typer entry points."""

import json
from dataclasses import make_dataclass
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from typer.testing import CliRunner

from glassbox_yolo import config as config_module
from glassbox_yolo.cli import app
from glassbox_yolo.config import SimplifiedConfig, load_config
from glassbox_yolo.core.utils import load_checkpoint_file
from glassbox_yolo.engine.checkpoint import load_model_from_checkpoint
from glassbox_yolo.engine.trainer import Trainer
from glassbox_yolo.model import build_model
from glassbox_yolo.train import normalize_resume_args


def test_config_validates_and_preserves_json_aliases() -> None:
    config = load_config(
        {"model": "yolo11.yaml", "data": "data.yaml", "batch": 8, "validate": False, "optimizer": "SGD"}
    )
    assert config.batch_size == 8
    assert config.optimizer == "sgd"
    assert config.validate is False
    assert config.model_dump()["validate"] is False
    assert config.updated(validate=True).validate is True
    with pytest.raises(ValidationError):
        config.updated(batch_size=0)
    with pytest.raises(ValidationError):
        config.updated(optimizer="unknown")
    with pytest.raises(ValidationError):
        config.updated(typo=True)


def test_nested_pretrained_ema_configuration() -> None:
    config = load_config({"model": "yolo11.yaml", "data": "data.yaml", "training": {"pretrained_use_ema": False}})
    assert config.pretrained_use_ema is False
    assert config.model_dump()["pretrained_use_ema"] is False


@pytest.mark.parametrize("command", ["train", "val", "predict", "export"])
def test_unified_cli_help(command: str) -> None:
    result = CliRunner().invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output


def test_legacy_resume_syntax() -> None:
    assert normalize_resume_args(["train", "--resume", "last.pt"]) == ["train", "--resume-from", "last.pt"]
    assert normalize_resume_args(["train", "--resume", "--epochs", "2"]) == ["train", "--resume", "--epochs", "2"]


def test_training_cli_invalid_extra(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text("{}", encoding="utf-8")
    result = CliRunner().invoke(app, ["train", "--config", str(path), "--extra", "[]"])
    assert result.exit_code == 2
    assert "JSON object" in result.output


def test_restore_actual_legacy_dataclass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    legacy_package = types.ModuleType("yolo")
    legacy_package.__path__ = []
    legacy_config = types.ModuleType("yolo.config")
    legacy_package.config = legacy_config
    cls = make_dataclass("SimplifiedConfig", [("model", str), ("data", str), ("validate", bool)])
    cls.__module__ = "yolo.config"
    legacy_config.SimplifiedConfig = cls
    monkeypatch.setitem(sys.modules, "yolo", legacy_package)
    monkeypatch.setitem(sys.modules, "yolo.config", legacy_config)
    path = tmp_path / "old.pt"
    torch.save({"config": cls("yolo11.yaml", "data.yaml", False)}, path)
    monkeypatch.undo()
    restored = load_checkpoint_file(path)["config"]
    assert isinstance(restored, config_module.SimplifiedConfig)
    assert restored.validate is False


@pytest.mark.parametrize("aux", [False, True])
def test_training_checkpoint_roundtrip(tiny_config: SimplifiedConfig, tmp_path: Path, aux: bool) -> None:
    config = tiny_config.updated(
        model=str(Path(tiny_config.model).with_name("yolo11n_auxhead.yaml" if aux else "yolo11n.yaml")),
        project=str(tmp_path),
        name="smoke",
        export_onnx=False,
        warmup_epochs=0,
        do_ema=False,
        reference_batch_size=tiny_config.batch_size,
    )
    trainer = Trainer(build_model(config), config)
    assert trainer.has_aux == aux
    before = next(trainer.model.parameters()).detach().clone()
    result = trainer.fit()
    assert not torch.equal(before, next(trainer.model.parameters()))
    path = Path(result["best_model"])
    payload = torch.load(path, weights_only=True, map_location="cpu")
    assert isinstance(payload["config"], dict)
    assert "ema" not in payload
    assert "model_yaml" in payload
    loaded = load_model_from_checkpoint(path)
    assert loaded.model.nc == 2
    assert loaded.weights_key == "model"
    if aux:
        assert result["aux_train_loss"] > 0
        slim = load_model_from_checkpoint(path, export=True).model
        assert loaded.model.has_aux and not slim.has_aux
        with torch.inference_mode():
            image = torch.rand(1, 3, config.imgsz, config.imgsz)
            main, _ = loaded.model(image)
            torch.testing.assert_close(slim(image)[0], main[0], rtol=0, atol=0)
    assert json.loads((path.parents[1] / "training_config.json").read_text())["validate"] is True


def test_aux_loss_overrides_are_independent() -> None:
    config = load_config(
        {
            "model": "yolo11n_auxhead.yaml",
            "data": "data.yaml",
            "training": {"aux_lambda": 0.4},
            "extra": {"box_gain": 7.5, "aux_loss": {"topk": 3}},
        }
    )
    assert config.aux_lambda == 0.4
    assert config.aux_loss_config.box_gain == config.loss_config.box_gain
    assert config.aux_loss_config.strides == (4, 8, 16)
    assert config.aux_loss_config.topk == 3 and config.loss_config.topk == 10
