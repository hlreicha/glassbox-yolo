"""Exercise an installed wheel outside the repository without network access."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from glassbox_yolo import GlassboxYOLO, InferenceConfig, SimplifiedConfig
from glassbox_yolo.engine.export import resolve_model_cfg
from glassbox_yolo.model import build_model


def main() -> None:
    """Check packaged architecture resources and a real inference round trip."""
    assert Path(resolve_model_cfg("yolo11.yaml")).is_file()
    assert Path(resolve_model_cfg("yolo11s.yaml")).is_file()
    with TemporaryDirectory() as folder:
        config = SimplifiedConfig(model="yolo11.yaml", data="unused.yaml", imgsz=64, extra={"nc": 2})
        model = build_model(config)
        checkpoint = Path(folder) / "smoke.pt"
        torch.save(
            {"model": model.state_dict(), "model_yaml": model.yaml, "config": config.model_dump(mode="json")},
            checkpoint,
        )
        detector = GlassboxYOLO(checkpoint, device="cpu")
        results = detector.predict(np.zeros((64, 64, 3), dtype=np.uint8), options=InferenceConfig(imgsz=64))
        assert len(results) == 1 and results[0].image_shape == (64, 64)


if __name__ == "__main__":
    main()
