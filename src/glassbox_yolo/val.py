import json
from pathlib import Path
from typing import Annotated, Dict

import typer

from .core.logger import configure_logging
from .data.dataset import create_dataloaders
from .engine.checkpoint import LoadedModel, load_model_from_checkpoint
from .engine.trainer import Trainer


def validate(
    weights: str | Path,
    data: str | Path | None = None,
    batch: int = 32,
    imgsz: int | None = None,
    device: str = "auto",
    workers: int = 4,
    use_ema: bool = True,
    per_class: bool = False,
) -> Dict[str, float]:
    """Evaluate a trainer checkpoint on the val split of a dataset yaml.

    Uses the same loss, NMS and mAP code as validation during training.
    """
    loaded = load_model_from_checkpoint(weights, device=device, use_ema=use_ema)
    return validate_loaded_model(loaded, data, batch, imgsz, device, workers, per_class)


def validate_loaded_model(
    loaded: LoadedModel,
    data: str | Path | None = None,
    batch: int = 32,
    imgsz: int | None = None,
    device: str = "auto",
    workers: int = 4,
    per_class: bool = False,
) -> dict[str, float]:
    """Evaluate an already loaded detector without downloading it again."""
    overrides = {"device": device, "batch_size": batch, "workers": workers, "do_ema": False, "save": False}
    if data:
        overrides["data"] = str(data)
    if imgsz:
        overrides["imgsz"] = imgsz
    config = loaded.config.updated(**overrides)

    trainer = Trainer(loaded.model, config)
    _, trainer.val_loader = create_dataloaders(config, val_only=True)
    _, metrics = trainer.validate(config, trainer.val_loader)
    if per_class:
        trainer._log_per_class_metrics(metrics)
    return metrics


app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)


@app.command()
def val_command(
    weights: Annotated[str, typer.Option(help="Local checkpoint or yolo11n/yolo11s.")],
    data: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    batch: Annotated[int, typer.Option(min=1)] = 32,
    imgsz: Annotated[int | None, typer.Option(min=1)] = None,
    device: str = "auto",
    workers: Annotated[int, typer.Option(min=0)] = 4,
    no_ema: Annotated[bool, typer.Option("--no-ema")] = False,
    per_class: Annotated[bool, typer.Option("--per-class")] = False,
    json_output: Annotated[Path | None, typer.Option("--json", dir_okay=False)] = None,
) -> None:
    """Evaluate loss, precision, recall and mAP on the validation split."""
    configure_logging()
    metrics = validate(weights, data, batch, imgsz, device, workers, not no_ema, per_class)
    if json_output is not None:
        json_output.parent.mkdir(parents=True, exist_ok=True)
        json_output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Run the validation CLI."""
    app()


if __name__ == "__main__":
    main()
