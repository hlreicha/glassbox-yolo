import sys

import numpy as np
import pytest
import yaml

from glassbox_yolo.data import dataset as dataset_module
from glassbox_yolo.data.augmentations import RandomAffine
from glassbox_yolo.data.dataset import create_dataloaders
from glassbox_yolo.engine.trainer import Trainer


@pytest.mark.parametrize("input_size,border", [(64, (0, 0)), (128, (-32, -32))])
def test_affine_centres_image_and_boxes_without_random_transforms(input_size, border) -> None:
    output_size = 64
    centre = input_size // 2
    image = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    image[centre - 8 : centre + 8, centre - 8 : centre + 8] = 255
    data = {
        "image": image,
        "bboxes": np.array([[centre - 8, centre - 8, centre + 8, centre + 8]], dtype=np.float32),
        "cls": np.array([[0]], dtype=np.float32),
        "normalized": False,
        "mosaic_border": border,
    }
    transform = RandomAffine(imgsz=output_size, scale=0.0, translate=0.0)
    result = transform(data)
    offset = (input_size - output_size) // 2
    np.testing.assert_array_equal(result["image"], image[offset : offset + output_size, offset : offset + output_size])
    np.testing.assert_allclose(result["bboxes"], [[24, 24, 40, 40]])
    np.testing.assert_array_equal(result["cls"], [[0]])


def test_val_only_does_not_need_a_train_split(tiny_config, tmp_path) -> None:
    data = yaml.safe_load(open(tiny_config.data))
    del data["train"]
    val_only_yaml = tmp_path / "val_only.yaml"
    val_only_yaml.write_text(yaml.safe_dump(data))
    config = tiny_config.updated(data=str(val_only_yaml))

    train_loader, val_loader = create_dataloaders(config, val_only=True)
    assert train_loader is None
    assert len(val_loader.dataset) == 8
    with pytest.raises(KeyError):
        create_dataloaders(config)


@pytest.mark.skipif(sys.platform != "linux", reason="relies on fork-started dataloader workers")
def test_close_mosaic_reaches_persistent_workers(tiny_config, tmp_path, monkeypatch) -> None:
    flags = tmp_path / "mosaic_flags.log"
    original = dataset_module.YoloDataset.__getitem__

    def traced(self, idx):
        with open(flags, "a") as f:
            f.write(f"{self.mosaic}\n")
        return original(self, idx)

    monkeypatch.setattr(dataset_module.YoloDataset, "__getitem__", traced)
    config = tiny_config.updated(workers=2)
    train_loader, _ = create_dataloaders(config)

    def mosaic_flags_for_one_epoch():
        flags.write_text("")
        for _ in train_loader:
            pass
        return flags.read_text().split()

    assert set(mosaic_flags_for_one_epoch()) == {"True"}

    trainer = Trainer.__new__(Trainer)
    trainer.config = config
    trainer.train_loader = train_loader
    trainer._close_mosaic()

    assert set(mosaic_flags_for_one_epoch()) == {"False"}
    assert set(mosaic_flags_for_one_epoch()) == {"False"}
