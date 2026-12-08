# Changelog

This document summarises the production-readiness changes proposed for upstream review.
Changes are unreleased; no new release version is implied.

## [Unreleased]

### Added

- Unified Typer CLI (`glassbox-yolo`) with `train`, `val`, `predict`, `export` and `download` subcommands.
- Version-pinned pretrained model registry for YOLO11n and YOLO11s, including both PyTorch and ONNX assets from the upstream `pretrained-weights-v2` release.
- `download_weights()` and `resolve_weights()` Python APIs, with immutable artifact metadata and typed model/format enums.
- Automatic first-use download of official PyTorch checkpoints when passing `yolo11n` or `yolo11s` to prediction, validation, training or export. Explicit prefetching is available via `glassbox-yolo download`.
- Cross-platform, release-versioned model cache, configurable through `GLASSBOX_YOLO_CACHE_DIR`; offline operation via `GLASSBOX_YOLO_OFFLINE` or the download command's `--offline` flag.
- SHA-256 verification using digests published by GitHub for all four official release assets. Existing cached files are verified before reuse. Downloads are streamed to unique temporary files and atomically published only after verification, with timeouts, bounded retries and progress logging.
- Validated Pydantic training configuration, optimizer enum, and frozen/slotted model metadata dataclasses.
- Python 3.13 as the default development interpreter and CI coverage for the declared Python 3.10–3.13 range.
- Regression coverage for config validation, CLI behaviour, legacy checkpoint restoration, training/checkpoint round trips, and the pretrained-weight workflow. Two optional network-dependent tests exercise real release assets.

### Changed

- Consolidated project metadata and build configuration in `pyproject.toml` using Hatchling, with `uv` for development and dependency management.
- Completed the `src/glassbox_yolo` package migration, updating imports, entry points, tests and bundled architecture paths.
- Migrated the command-line implementations from argparse to Typer, retaining the existing `yolo-train`, `yolo-val` and `yolo-predict` console scripts and adding `yolo-export`.
- Standardised on Python's `logging` module; CLI entry points configure console logging without configuring the application root logger on library import.
- Updated pre-commit to match the repository layout and exclude generated files, model artifacts, virtual environments and caches. Established a staged Ruff lint baseline rather than claiming comprehensive lint/type-check conformance.
- Removed unnecessary future imports, mutable defaults and duplicated CLI code in the refactored areas; added documentation and stronger typing where appropriate.
- New checkpoints include architecture metadata and store configuration as a plain mapping. Inference and export share checkpoint reconstruction logic. Known legacy configuration classes remain supported.
- Dataset caches use JSON instead of pickle; existing pickle caches are ignored.
- The pretrained model identifier selects the correct architecture scale for older official checkpoints without embedded architecture; `use_model_config: true` remains an explicit override.
- Local checkpoint paths continue to take precedence over model identifiers. The resume mechanism remains local-only. A freshly exported ONNX model is kept separate from the official cached artifact.

### Fixed

- Stale package paths and console entry points resulting from the source layout migration.
- Training epochs with fewer batches than the gradient accumulation interval now perform an optimizer step.
- Checkpoints no longer save unused EMA weights when EMA is disabled; inference falls back to raw weights when EMA is absent.
- DataLoader worker initialization is compatible with spawn-based multiprocessing.
- Export rejects destinations that would overwrite the input checkpoint or an official cached release artifact.

### Security

- Checkpoint loading defaults to PyTorch's restricted `weights_only=True` mode, with allowlisting of known legacy configuration types. Arbitrary pickle loading requires an explicit trust opt-in through the lower-level checkpoint API.
- Official release files are verified against pinned SHA-256 digests before use. Failed or interrupted downloads do not publish partial files as valid cached artifacts. The same verification is applied when using the offline cache.
- The cache and registry are separate from package installation: no pretrained assets are bundled in the distribution or fetched at import/install time.

### Removed

- Obsolete machine-specific `requirements.txt`.
- Monorepo-specific hooks and references to nonexistent scripts.
- Direct print-based output in the refactored package.

### Migration notes

- Change Python imports from `yolo` to `glassbox_yolo`.
- Replace `dataclasses.asdict(config)` with `config.model_dump()` and `dataclasses.replace(config, ...)` with `config.updated(...)`.
- The training JSON schema retains the existing field names and aliases, including `validate`. Pydantic now rejects invalid configuration values.
- Existing checkpoint paths still work. Alternatively, use `"pretrained": "yolo11n"` or `--weights yolo11s` to opt into official pretrained downloads.
- To deploy without network access, populate the cache first, then set `GLASSBOX_YOLO_OFFLINE=1`.
- ONNX downloads are for use by an external runtime; the existing predict/val/train/export commands consume PyTorch checkpoints. No ONNX inference backend has been added.
- Use string-valued `Enum` classes rather than Python 3.11-only `StrEnum` to retain Python 3.10 compatibility.

### Verification and follow-up

- The CPU test suite passes on Python 3.13.5 / PyTorch 2.10.0, including mocked HTTP downloads and real synthetic checkpoint inference. The two opt-in tests of the official assets were skipped in the restricted development environment.
- The release asset filenames and SHA-256 digests were checked against the upstream [release assets page](https://github.com/hlreicha/glassbox-yolo/releases/expanded_assets/pretrained-weights-v2). Actual asset download and deserialization must still be verified in a network-enabled environment.
- Run `uv sync`, commit the generated `uv.lock`, run Ruff/pre-commit, execute the opt-in release smoke tests and build the distribution before merging or publishing. Dependency downloads were unavailable in the development environment, so the full hook run and wheel build were not verified.
- CUDA, ONNX export/runtime parity and full COCO evaluation remain to be verified. The existing tensor-contiguity and multiprocessing fork warnings remain.
- Further incremental decomposition of the trainer, complete cache invalidation, strict typing and comprehensive docstring enforcement remain follow-up work; this PR does not claim to complete them.
