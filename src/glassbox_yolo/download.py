"""CLI for prefetching official model artifacts without running inference."""

from pathlib import Path
from typing import Annotated

import typer

from .core.logger import configure_logging, log_error, log_info
from .weights import PretrainedModel, WeightDownloadError, WeightFormat, download_weights


def download_command(
    model: Annotated[PretrainedModel | None, typer.Argument(help="Official model identifier.")] = None,
    format: Annotated[WeightFormat | None, typer.Option("--format", help="Artifact format (default: pt).")] = None,
    all_models: Annotated[
        bool, typer.Option("--all", help="Download both models; both formats unless --format is set.")
    ] = False,
    cache_dir: Annotated[Path | None, typer.Option(file_okay=False, help="Override the cache root.")] = None,
    offline: Annotated[bool, typer.Option("--offline", help="Verify cached artifacts without network access.")] = False,
) -> None:
    """Download and verify official pretrained assets."""
    configure_logging()
    if (model is None) == (not all_models):
        raise typer.BadParameter("Specify a model identifier or --all, but not both.")
    models = list(PretrainedModel) if all_models else [model]
    formats = [format] if format is not None else list(WeightFormat) if all_models else [WeightFormat.PT]
    for selected_model in models:
        for selected_format in formats:
            try:
                path = download_weights(
                    selected_model, selected_format, cache_dir=cache_dir, offline=True if offline else None
                )
            except (WeightDownloadError, OSError) as exc:
                log_error("%s", exc)
                raise typer.Exit(code=1) from exc
            log_info("Ready: %s", path)
