"""Optional ONNX export and numerical comparison against PyTorch."""

from pathlib import Path

import numpy as np
import pytest
import torch

from glassbox_yolo.engine.checkpoint import load_model_from_checkpoint
from glassbox_yolo.engine.export import export_onnx


def test_onnx_export_parity(tiny_checkpoint: Path, tmp_path: Path) -> None:
    """Check graph validity and decoded outputs using identical inputs."""
    onnx = pytest.importorskip("onnx")
    runtime = pytest.importorskip("onnxruntime")
    path = export_onnx(tiny_checkpoint, output=tmp_path / "model.onnx", imgsz=64, fuse=False, use_ema=True)
    onnx.checker.check_model(str(path))
    session = runtime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    model = load_model_from_checkpoint(tiny_checkpoint, use_ema=True).model
    image = np.random.default_rng(42).random((1, 3, 64, 64), dtype=np.float32)
    with torch.inference_mode():
        expected, _ = model(torch.from_numpy(image))
    actual = session.run(["output0"], {"images": image})[0]
    np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("model_name", ["yolo11n", "yolo11s"])
def test_official_onnx_parity(model_name: str) -> None:
    """Compare published FP32 exports with the corresponding fused EMA model."""
    import os

    if os.environ.get("GLASSBOX_YOLO_TEST_RELEASE") != "1":
        pytest.skip("requires real release downloads")
    onnx = pytest.importorskip("onnx")
    runtime = pytest.importorskip("onnxruntime")
    from glassbox_yolo import download_weights

    path = download_weights(model_name, "onnx")
    onnx.checker.check_model(str(path))
    model = load_model_from_checkpoint(model_name, use_ema=True).model
    with torch.no_grad():
        model.fuse()
        image = np.random.default_rng(42).random((1, 3, 640, 640), dtype=np.float32)
        expected, _ = model(torch.from_numpy(image))
    session = runtime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {session.get_inputs()[0].name: image})[0]
    np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-3, atol=1e-2)
