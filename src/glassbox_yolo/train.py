"""Training CLI and validated runtime overrides."""

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from .core.logger import configure_logging, log_info
from .pipeline import run_training

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)


@app.command()
def train_command(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, readable=True, help="Training JSON file.")],
    weights: Annotated[str | None, typer.Option(help="Local checkpoint or yolo11n/yolo11s.")] = None,
    epochs: Annotated[int | None, typer.Option(min=1)] = None,
    batch: Annotated[int | None, typer.Option(min=1)] = None,
    imgsz: Annotated[int | None, typer.Option(min=1)] = None,
    device: str | None = None,
    project: str | None = None,
    name: str | None = None,
    no_validate: Annotated[bool, typer.Option("--no-validate")] = False,
    resume: Annotated[bool, typer.Option("--resume")] = False,
    resume_from: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    extra: str | None = None,
) -> None:
    """Train a detector using a JSON configuration."""
    configure_logging()
    if resume and resume_from is not None:
        raise typer.BadParameter("Use either --resume or --resume-from, not both.")
    values: dict[str, Any] = {
        "pretrained": str(weights) if weights else None,
        "epochs": epochs,
        "batch_size": batch,
        "imgsz": imgsz,
        "device": device,
        "project": project,
        "name": name,
        "resume": str(resume_from) if resume_from else True if resume else None,
    }
    overrides = {key: value for key, value in values.items() if value is not None}
    if extra is not None:
        try:
            parsed = json.loads(extra)
        except json.JSONDecodeError as exc:
            raise typer.BadParameter("Expected a JSON object.", param_hint="--extra") from exc
        if not isinstance(parsed, dict):
            raise typer.BadParameter("Expected a JSON object.", param_hint="--extra")
        overrides["extra"] = parsed
    metrics = run_training(config, overrides=overrides or None, validate=False if no_validate else None)
    if metrics is not None:
        log_info("Training result: %s", metrics)


def normalize_resume_args(args: list[str]) -> list[str]:
    """Translate legacy optional-value --resume PATH syntax for Typer."""
    result = list(args)
    for index, arg in enumerate(result):
        if arg == "--resume" and index + 1 < len(result) and not result[index + 1].startswith("-"):
            result[index] = "--resume-from"
        elif arg.startswith("--resume="):
            result[index] = arg.replace("--resume=", "--resume-from=", 1)
    return result


def main() -> None:
    """Run the training CLI."""
    app(args=normalize_resume_args(sys.argv[1:]))


if __name__ == "__main__":
    main()
