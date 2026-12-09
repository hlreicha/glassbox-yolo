"""Regression coverage for stricter checkpoint, dataset and application APIs."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from glassbox_yolo import GlassboxYOLO, InferenceConfig, WeightLoadingPolicy
from glassbox_yolo.config import SimplifiedConfig
from glassbox_yolo.core.model import SimplifiedDetectionModel
from glassbox_yolo.core.utils import apply_state_dict, load_checkpoint_file
from glassbox_yolo.data.dataset import load_data_split
from glassbox_yolo.engine.random_state import capture_rng_state, restore_rng_state, seed_everything
from glassbox_yolo.engine.trainer import Trainer
from glassbox_yolo.model import build_model


def test_strict_loading_does_not_mutate_on_error(tiny_config: SimplifiedConfig) -> None:
    model = build_model(tiny_config)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    source = {key: torch.zeros_like(value) for key, value in before.items()}
    source.pop(next(iter(source)))
    with pytest.raises(ValueError, match="does not match"):
        apply_state_dict(source, model)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())
    report = apply_state_dict(source, model, policy=WeightLoadingPolicy.PARTIAL)
    assert len(report.missing) == 1


def test_transfer_rejects_backbone_mismatch(tiny_config: SimplifiedConfig) -> None:
    source = build_model(tiny_config)
    target = SimplifiedDetectionModel(source.yaml, number_of_classes=3)
    report = apply_state_dict(source.state_dict(), target, policy=WeightLoadingPolicy.TRANSFER)
    assert report.incompatible and all(".class_conv." in key for key in report.incompatible)
    state = dict(source.state_dict())
    state.pop(next(iter(state)))
    with pytest.raises(ValueError, match="does not match"):
        apply_state_dict(state, target, policy=WeightLoadingPolicy.TRANSFER)


def test_dataset_cache_updates_after_label_edit(tiny_dataset: Path) -> None:
    data, _ = load_data_split(tiny_dataset, "train")
    before = data["labels"][0]["bboxes"].copy()
    label = tiny_dataset.parent / "labels/train/train_0.txt"
    label.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    updated, nc = load_data_split(tiny_dataset, "train")
    assert nc == 2
    assert updated["fingerprint"] != data["fingerprint"]
    assert not np.array_equal(before, updated["labels"][0]["bboxes"])
    np.testing.assert_allclose(updated["labels"][0]["bboxes"], [[0.5, 0.5, 0.25, 0.25]])
    label.unlink()
    updated, _ = load_data_split(tiny_dataset, "train")
    assert not updated["labels"][0]["bboxes"].size


def test_model_seed_reproducibility(tiny_config: SimplifiedConfig) -> None:
    first = build_model(tiny_config.updated(seed=42))
    second = build_model(tiny_config.updated(seed=42))
    third = build_model(tiny_config.updated(seed=43))
    assert all(torch.equal(value, second.state_dict()[key]) for key, value in first.state_dict().items())
    assert not torch.equal(next(first.parameters()), next(third.parameters()))


def test_rng_roundtrip_is_weights_only_safe(tmp_path: Path) -> None:
    seed_everything(123)
    path = tmp_path / "rng.pt"
    torch.save(capture_rng_state(), path)
    expected = (random.random(), np.random.random(), torch.rand(3))
    seed_everything(1)
    restore_rng_state(load_checkpoint_file(path))
    assert random.random() == expected[0]
    assert np.random.random() == expected[1]
    assert torch.equal(torch.rand(3), expected[2])


def test_resume_missing_fails_before_creating_output(tiny_config: SimplifiedConfig, tmp_path: Path) -> None:
    trainer = Trainer(build_model(tiny_config), tiny_config.updated(resume=True, project=str(tmp_path), name="missing"))
    with pytest.raises(FileNotFoundError, match="Resume checkpoint"):
        trainer.fit()
    assert not (tmp_path / "missing").exists()


def test_resume_training_roundtrip(tiny_config: SimplifiedConfig, tmp_path: Path) -> None:
    config = tiny_config.updated(
        project=str(tmp_path),
        name="resume",
        export_onnx=False,
        warmup_epochs=0,
        do_ema=False,
        reference_batch_size=tiny_config.batch_size,
    )
    trainer = Trainer(build_model(config), config)
    trainer.fit()
    checkpoint = tmp_path / "resume/train/weights/last.pt"
    payload = load_checkpoint_file(checkpoint)
    assert payload["epoch"] == 1 and "python_rng" in payload and "numpy_rng" in payload
    resumed = config.updated(resume=str(checkpoint), epochs=2, pretrained="nonexistent.pt")
    Trainer(build_model(resumed), resumed).fit()
    assert load_checkpoint_file(checkpoint)["epoch"] == 2


def test_public_api_accepts_batch_and_input_formats(tiny_checkpoint: Path) -> None:
    detector = GlassboxYOLO.from_pretrained(tiny_checkpoint, device="cpu")
    bgr = np.zeros((32, 64, 3), dtype=np.uint8)
    tensor = torch.zeros(3, 32, 64)
    pil = Image.fromarray(bgr)
    options = InferenceConfig(imgsz=64, conf=0.0, batch_size=2, max_det=5)
    results = detector.predict([bgr, tensor, pil], options=options)
    assert len(results) == 3
    assert all(result.image_shape == (32, 64) for result in results)
    assert all(len(result.detections) <= 5 for result in results)
    assert len(detector.predict(torch.stack([tensor, tensor]), options=options)) == 2
    assert len(detector.predict(np.stack([bgr, bgr]), options=options)) == 2
    assert detector.predict([], options=options) == []
    with pytest.raises(ValueError, match="uint8"):
        detector.predict(bgr.astype(np.float32))
    with pytest.raises(ValidationError):
        InferenceConfig(imgsz=63)


def test_api_fine_tunes_local_legacy_checkpoint(
    tiny_checkpoint: Path, tiny_config: SimplifiedConfig, tmp_path: Path
) -> None:
    detector = GlassboxYOLO(tiny_checkpoint, device="cpu")
    config = tiny_config.updated(
        project=str(tmp_path),
        name="api",
        export_onnx=False,
        warmup_epochs=0,
        do_ema=False,
        reference_batch_size=tiny_config.batch_size,
    )
    result = detector.train(config)
    assert result.best_model is not None and result.best_model.is_file()
    assert result.epochs == 1


def test_gradient_accumulation_preserves_upstream_epoch_schedule(
    tiny_config: SimplifiedConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retain the upstream step interval even when an epoch ends mid-interval."""
    # Four batches per epoch, six iterations between optimizer steps.
    config = tiny_config.updated(
        epochs=3,
        reference_batch_size=24,
        warmup_epochs=0,
        validate=False,
        save=False,
        export_onnx=False,
        do_ema=True,
    )
    trainer = Trainer(build_model(config), config)
    steps_after_epoch: list[tuple[int, int]] = []
    train_epoch = trainer._train_epoch

    def record_steps(epoch: int, num_batches: int, num_warmups: int) -> torch.Tensor | None:
        assert num_batches == 4
        loss = train_epoch(epoch, num_batches, num_warmups)
        steps_after_epoch.append((trainer._last_optimized_step, trainer.ema.update_after_step))
        return loss

    monkeypatch.setattr(trainer, "_train_epoch", record_steps)
    trainer.fit()
    # No forced step in epoch 0; steps at global iterations 5 and 11.
    assert steps_after_epoch == [(-1, 0), (5, 1), (11, 2)]
