from pathlib import Path
from typing import Annotated, Dict, List

import cv2
import typer

from .core.logger import configure_logging, log_info, log_warning
from .engine.checkpoint import load_model_from_checkpoint
from .engine.predictor import Predictor, draw_detections

IMG_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(source: str | Path) -> List[Path]:
    """Collect supported image files from a single path or directory."""
    source = Path(source)
    if source.is_dir():
        images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMG_FORMATS)
    elif source.is_file() and source.suffix.lower() in IMG_FORMATS:
        images = [source]
    else:
        raise FileNotFoundError(f"Source must be an image file or a directory of images: {source}")
    if not images:
        raise FileNotFoundError(f"No images found in {source}")
    return images


def predict(
    weights: str | Path,
    source: str | Path,
    output: str | Path = "runs/predict/exp",
    imgsz: int | None = None,
    conf: float = 0.25,
    iou: float = 0.45,
    max_det: int = 300,
    device: str = "auto",
    use_ema: bool = True,
    save_txt: bool = False,
) -> Dict[str, int]:
    """Run detection on an image or folder, writing annotated images to ``output``.

    Returns a mapping of image filename to number of detections.
    """
    loaded = load_model_from_checkpoint(weights, device=device, use_ema=use_ema)
    predictor = Predictor(loaded.model, imgsz=imgsz or int(loaded.config.imgsz), conf=conf, iou=iou, max_det=max_det)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    for path in collect_images(source):
        image = cv2.imread(str(path))
        if image is None:
            log_warning("Skipping unreadable image %s", path)
            continue
        detections = predictor(image)
        if not cv2.imwrite(str(output / path.name), draw_detections(image, detections, loaded.names)):
            raise OSError(f"Could not write prediction image to {output / path.name}")
        if save_txt:
            h, w = image.shape[:2]
            lines = [
                f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f} {s:.4f}"
                for x1, y1, x2, y2, s, c in detections
            ]
            (output / f"{path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[path.name] = len(detections)
        summary: Dict[str, int] = {}
        for cls in detections[:, 5].astype(int):
            summary[loaded.names[cls]] = summary.get(loaded.names[cls], 0) + 1
        log_info("%s: %s", path.name, ", ".join(f"{n} x{k}" for n, k in summary.items()) or "no detections")
    log_info("Results saved to %s", output)
    return counts


app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)


@app.command()
def predict_command(
    weights: Annotated[str, typer.Option(help="Local checkpoint or yolo11n/yolo11s.")],
    source: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option(file_okay=False)] = Path("runs/predict/exp"),
    imgsz: Annotated[int | None, typer.Option(min=1)] = None,
    conf: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.25,
    iou: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.45,
    max_det: Annotated[int, typer.Option(min=1)] = 300,
    device: str = "auto",
    no_ema: Annotated[bool, typer.Option("--no-ema")] = False,
    save_txt: Annotated[bool, typer.Option("--save-txt")] = False,
) -> None:
    """Run inference and save annotated images and optional labels."""
    configure_logging()
    predict(weights, source, output, imgsz, conf, iou, max_det, device, not no_ema, save_txt)


def main() -> None:
    """Run the prediction CLI."""
    app()


if __name__ == "__main__":
    main()
