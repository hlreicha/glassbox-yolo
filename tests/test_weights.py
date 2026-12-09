"""Offline regression tests for the official pretrained asset workflow."""

import hashlib
import io
import os
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError, URLError

import cv2
import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from glassbox_yolo import weights
from glassbox_yolo.cli import app
from glassbox_yolo.core.model import SimplifiedDetectionModel
from glassbox_yolo.core.utils import yaml_load
from glassbox_yolo.engine.checkpoint import load_model_from_checkpoint
from glassbox_yolo.engine.export import export_onnx, resolve_model_cfg
from glassbox_yolo.model import build_model
from glassbox_yolo.weights import PretrainedModel, WeightDownloadError, WeightFormat


@pytest.fixture
def fake_release(monkeypatch, tmp_path):
    """Replace release bytes and digests while retaining the real registry layout."""
    data = b"a test artifact"
    monkeypatch.setenv(weights.CACHE_ENV, str(tmp_path / "cache"))
    monkeypatch.delenv(weights.OFFLINE_ENV, raising=False)
    monkeypatch.setattr(
        weights,
        "ARTIFACTS",
        {key: replace(asset, sha256=hashlib.sha256(data).hexdigest()) for key, asset in weights.ARTIFACTS.items()},
    )
    calls = []

    def response(request, timeout):
        calls.append((request.full_url, timeout))
        return io.BytesIO(data)

    monkeypatch.setattr(weights, "urlopen", response)
    return data, calls


def test_registry_matches_release() -> None:
    assert len(weights.ARTIFACTS) == 4
    for (model, format), asset in weights.ARTIFACTS.items():
        assert asset.filename == f"pretrained_{model.value}.{format.value}"
        assert asset.url.endswith(f"/pretrained-weights-v2/{asset.filename}")
        assert len(bytes.fromhex(asset.sha256)) == 32


def test_first_download_and_offline_cache_hit(fake_release) -> None:
    data, calls = fake_release
    path = weights.resolve_weights("yolo11n")
    assert path.read_bytes() == data
    assert path.parent == weights.cache_directory()
    assert len(calls) == 1
    assert weights.resolve_weights("yolo11n", offline=True) == path
    assert len(calls) == 1
    assert not list(path.parent.glob("*.part"))


def test_corrupt_cache_repaired_or_rejected_offline(fake_release, monkeypatch) -> None:
    data, calls = fake_release
    path = weights.download_weights("yolo11s", "onnx")
    path.write_bytes(b"corrupt")
    monkeypatch.setenv(weights.OFFLINE_ENV, "1")
    with pytest.raises(WeightDownloadError, match="offline"):
        weights.download_weights("yolo11s", "onnx")
    assert len(calls) == 1
    assert weights.download_weights("yolo11s", "onnx", offline=False).read_bytes() == data
    assert len(calls) == 2


def test_hash_mismatch_does_not_publish(fake_release, monkeypatch) -> None:
    monkeypatch.setattr(weights, "urlopen", lambda *a, **kw: io.BytesIO(b"wrong bytes"))
    with pytest.raises(WeightDownloadError, match="SHA-256 mismatch"):
        weights.download_weights("yolo11n", retries=0)
    assert not list(weights.cache_directory().iterdir())


def test_retry_on_network_failure(fake_release, monkeypatch) -> None:
    data, _ = fake_release
    attempts = []

    def flaky(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise URLError("temporary failure")
        return io.BytesIO(data)

    monkeypatch.setattr(weights, "urlopen", flaky)
    monkeypatch.setattr(weights.time, "sleep", lambda delay: None)
    assert weights.download_weights("yolo11n", retries=1).read_bytes() == data
    assert len(attempts) == 2
    assert not list(weights.cache_directory().glob("*.part"))


def test_permanent_http_error_is_not_retried(fake_release, monkeypatch) -> None:
    attempts = []

    def missing(request, **kwargs):
        attempts.append(1)
        raise HTTPError(request.full_url, 404, "Not found", None, None)

    monkeypatch.setattr(weights, "urlopen", missing)
    with pytest.raises(WeightDownloadError, match="404"):
        weights.download_weights("yolo11n")
    assert len(attempts) == 1
    assert not list(weights.cache_directory().iterdir())


def test_local_paths_have_priority(fake_release, tmp_path, monkeypatch) -> None:
    _, calls = fake_release
    monkeypatch.chdir(tmp_path)
    Path("yolo11n").write_bytes(b"local")
    assert weights.resolve_weights("yolo11n") == Path("yolo11n")
    with pytest.raises(FileNotFoundError):
        weights.resolve_weights(Path("yolo11s"))
    with pytest.raises(FileNotFoundError):
        weights.resolve_weights("missing.pt")
    Path("local.onnx").touch()
    with pytest.raises(ValueError, match="ONNX"):
        weights.resolve_weights("local.onnx")
    assert not calls


def test_download_all_and_cli_validation(fake_release, tmp_path) -> None:
    _, calls = fake_release
    runner = CliRunner()
    result = runner.invoke(app, ["download", "--all", "--cache-dir", str(tmp_path / "custom")])
    assert result.exit_code == 0, result.output
    assert len(calls) == 4
    assert len(list(weights.cache_directory(tmp_path / "custom").iterdir())) == 4
    assert runner.invoke(app, ["download"]).exit_code == 2
    assert runner.invoke(app, ["download", "yolo11n", "--all"]).exit_code == 2
    assert runner.invoke(app, ["download", "yolo11n", "--offline"]).exit_code == 1
    assert len(calls) == 4


def test_download_single_format(fake_release) -> None:
    _, calls = fake_release
    result = CliRunner().invoke(app, ["download", "yolo11s", "--format", "onnx"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert calls[0][0].endswith("pretrained_yolo11s.onnx")


def _mock_checkpoint_download(monkeypatch, path: Path) -> None:
    """Serve a real local torch checkpoint through the download layer."""
    data = path.read_bytes()
    monkeypatch.setattr(
        weights,
        "ARTIFACTS",
        {key: replace(asset, sha256=hashlib.sha256(data).hexdigest()) for key, asset in weights.ARTIFACTS.items()},
    )
    monkeypatch.setattr(weights, "urlopen", lambda *args, **kwargs: io.BytesIO(data))


def test_predict_cli_accepts_identifier(fake_release, tiny_checkpoint, tmp_path, monkeypatch) -> None:
    _mock_checkpoint_download(monkeypatch, tiny_checkpoint)
    source = tmp_path / "image.png"
    cv2.imwrite(str(source), np.zeros((64, 64, 3), dtype=np.uint8))
    output = tmp_path / "out"
    result = CliRunner().invoke(
        app, ["predict", "--weights", "yolo11n", "--source", str(source), "--output", str(output), "--device", "cpu"]
    )
    assert result.exit_code == 0, result.exception
    assert (output / source.name).is_file()
    assert load_model_from_checkpoint("yolo11n").model.nc == 2


def test_small_legacy_checkpoint_uses_matching_architecture(fake_release, tiny_config, tmp_path, monkeypatch) -> None:
    yaml = yaml_load(resolve_model_cfg("yolo11.yaml"))
    yaml["scale"] = "s"
    model = SimplifiedDetectionModel(yaml, number_of_classes=2)
    path = tmp_path / "legacy.pt"
    torch.save({"model": model.state_dict(), "config": tiny_config.model_dump()}, path)
    _mock_checkpoint_download(monkeypatch, path)
    result = build_model(tiny_config.updated(pretrained="yolo11s"))
    assert result.yaml["scale"] == "s"
    assert all(torch.equal(tensor, result.state_dict()[key]) for key, tensor in model.state_dict().items())


def test_export_cannot_overwrite_cached_release(fake_release, tiny_checkpoint, monkeypatch) -> None:
    _mock_checkpoint_download(monkeypatch, tiny_checkpoint)
    pt = weights.resolve_weights("yolo11n")
    with pytest.raises(ValueError, match="official pretrained weight cache"):
        export_onnx("yolo11n", output=pt.with_suffix(".onnx"))
    with pytest.raises(ValueError, match="input checkpoint"):
        export_onnx(pt, output=pt)


@pytest.mark.parametrize("model", list(PretrainedModel))
@pytest.mark.skipif(os.environ.get("GLASSBOX_YOLO_TEST_RELEASE") != "1", reason="requires real release downloads")
def test_real_upstream_release(model) -> None:
    """Opt-in smoke test for official checksums, safe loading and CPU inference."""
    pt = weights.download_weights(model)
    onnx = weights.download_weights(model, WeightFormat.ONNX)
    assert pt.is_file() and onnx.is_file()
    loaded = load_model_from_checkpoint(pt, device="cpu")
    assert loaded.scale == model.scale
    assert loaded.model.nc == 80
    assert loaded.weights_key == "ema"
    with torch.inference_mode():
        result = loaded.model(torch.zeros(1, 3, 640, 640))
    predictions, _ = result
    assert predictions.shape == (1, 84, 8400)
    assert torch.isfinite(predictions).all()
