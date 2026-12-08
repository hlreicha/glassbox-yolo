"""Export a trained detector to ONNX from a config or checkpoint."""

from pathlib import Path
from typing import Annotated

import typer

from .config import load_config
from .core.logger import configure_logging
from .engine.export import export_onnx

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)


@app.command()
def export_command(
    config: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    weights: Annotated[str | None, typer.Option(help="Local checkpoint or yolo11n/yolo11s.")] = None,
    output: Annotated[Path | None, typer.Option(dir_okay=False)] = None,
    imgsz: Annotated[int | None, typer.Option(min=1)] = None,
    opset: Annotated[int | None, typer.Option(min=1)] = None,
    dynamic: Annotated[bool | None, typer.Option("--dynamic/--static")] = None,
    simplify: Annotated[bool | None, typer.Option("--simplify/--no-simplify")] = None,
    ema: Annotated[bool | None, typer.Option("--ema/--no-ema")] = None,
) -> None:
    """Export a checkpoint to ONNX (install the export extra first)."""
    configure_logging()
    settings = load_config(config) if config else None
    if weights is None:
        if settings is None:
            raise typer.BadParameter("Supply --config or --weights.")
        weights = str(Path(settings.project or "runs") / (settings.name or "exp") / "train" / "weights" / "best.pt")
    export_onnx(
        weights,
        output=output,
        imgsz=imgsz if imgsz is not None else settings.imgsz if settings else None,
        opset=opset if opset is not None else settings.export_opset if settings else 12,
        dynamic=dynamic if dynamic is not None else settings.export_dynamic if settings else False,
        simplify=simplify if simplify is not None else settings.export_simplify if settings else False,
        use_ema=ema if ema is not None else settings.export_ema if settings else False,
    )


def main() -> None:
    """Run the ONNX export CLI."""
    app()


if __name__ == "__main__":
    main()
