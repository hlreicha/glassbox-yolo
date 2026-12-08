"""Unified Glassbox YOLO command line interface."""

import sys

import typer

from .download import download_command
from .export_onnx import export_command
from .predict import predict_command
from .train import normalize_resume_args, train_command
from .val import val_command

app = typer.Typer(name="glassbox-yolo", no_args_is_help=True, pretty_exceptions_show_locals=False)
app.command("train")(train_command)
app.command("val")(val_command)
app.command("predict")(predict_command)
app.command("export")(export_command)
app.command("download")(download_command)


def main() -> None:
    """Run the unified command line interface."""
    app(args=normalize_resume_args(sys.argv[1:]))


if __name__ == "__main__":
    main()
