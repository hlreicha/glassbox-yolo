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

- Public `GlassboxYOLO` API for batched, file-free inference, validation, fine-tuning and ONNX export, with validated `InferenceConfig`, `TrainingResult`, and frozen/slotted detection records.
- Explicit `WeightLoadingPolicy` and immutable `WeightLoadReport` for strict, transfer and partial loading.
- `LossConfig` validates loss-specific settings while preserving the existing JSON `extra` field.
- Contributor and security documentation, runnable Python examples, an isolated installed-wheel smoke test, optional ONNX parity tests, cross-platform CPU CI, coverage reporting and scheduled release-asset integration tests.
- Dependency-update configuration and advisory type/dependency/security diagnostics.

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

- Centralized Python, NumPy and PyTorch seeding before model creation and training; workers are explicitly seeded.
- Versioned dataset cache fingerprints include annotation contents and image metadata rather than directory timestamps alone.
- Split epoch training and resume resolution from `Trainer.fit()`, retaining the upstream gradient-accumulation step schedule (no forced final-batch optimizer step). Training checkpoints now persist RNG and early-stopping state and are saved atomically.
- Preserved the committed `uv.lock`; CI checks its consistency, with separate CPU-backend environments for accelerator-specific tests.
- Made the README package-first with `uv add` installation, standalone dataset and training configurations, and detailed public Python API workflows. Source-checkout and development setup remain in `CONTRIBUTING.md`.
- Added YOLO-related PyPI keywords and more specific scientific/engineering classifiers. Retained Python 3.10–3.13 support.

### Fixed

- Stale package paths and console entry points resulting from the source layout migration.
- Fine-tuning preserves the raw/EMA weight selection made when loading the public detector; configuration-driven training supports `pretrained_use_ema` (defaults to true).
- CI installs test tools and integration dependencies from the declared dependency groups instead of relying on a test extra.
- Checkpoints no longer save unused EMA weights when EMA is disabled; inference falls back to raw weights when EMA is absent.
- DataLoader worker initialization is compatible with spawn-based multiprocessing.
- Export rejects destinations that would overwrite the input checkpoint or an official cached release artifact.

- Resume now raises for a missing checkpoint or missing training state rather than starting a fresh run. Model construction uses the resume checkpoint architecture instead of downloading initial pretrained weights again.
- Transfer loading rejects missing/unexpected entries and non-classification shape mismatches before modifying model tensors. Strict loading also rejects classification mismatches.
- Legacy local trainer checkpoints can recover the correct architecture scale for fine-tuning.
- Dataset class counts respect declared class metadata, including splits with absent classes; edits, deletions and additions of annotations invalidate caches.
- Best-checkpoint selection prefers validated fitness over warmup-only results. Removed the tensor-contiguity warning in metric interpolation.

### Security

- Checkpoint loading defaults to PyTorch's restricted `weights_only=True` mode, with allowlisting of known legacy configuration types. Arbitrary pickle loading requires an explicit trust opt-in through the lower-level checkpoint API.
- Official release files are verified against pinned SHA-256 digests before use. Failed or interrupted downloads do not publish partial files as valid cached artifacts. The same verification is applied when using the offline cache.
- The cache and registry are separate from package installation: no pretrained assets are bundled in the distribution or fetched at import/install time.

### Removed

- Obsolete machine-specific `requirements.txt`.
- Direct print-based output in the refactored package.

### Migration notes

- Change Python imports from `yolo` to `glassbox_yolo`.
- Replace `dataclasses.asdict(config)` with `config.model_dump()` and `dataclasses.replace(config, ...)` with `config.updated(...)`.
- The training JSON schema retains the existing field names and aliases, including `validate`. Pydantic now rejects invalid configuration values.
- Existing checkpoint paths still work. Alternatively, use `"pretrained": "yolo11n"` or `--weights yolo11s` to opt into official pretrained downloads.
- To deploy without network access, populate the cache first, then set `GLASSBOX_YOLO_OFFLINE=1`.
- ONNX downloads are for use by an external runtime; the existing predict/val/train/export commands consume PyTorch checkpoints. No ONNX inference backend has been added.
- Use string-valued `Enum` classes rather than Python 3.11-only `StrEnum` to retain Python 3.10 compatibility.

- Fine-tuning with a changed class count uses the `transfer` policy by default. Set `weight_loading_policy` to `partial` only when deliberately accepting arbitrary compatible subsets from different architectures.
- Explicit resume requests now fail if the checkpoint is missing, lacks optimizer/scheduler state, or has already reached the requested epoch count.
- Image array inputs to the public API are BGR uint8; PIL and tensor inputs are RGB. Batch output order matches input order.

### Verification and follow-up

- Python 3.13.5 / PyTorch 2.10.0 CPU: 52 tests passed, with 76% line coverage, including checkpoint resume, transfer policies, RNG round trip, dataset fingerprinting, and the public inference/training API. The two real-release tests, two official ONNX parity tests and optional local ONNX parity test were skipped because network downloads and ONNX dependencies were unavailable.
- `uv lock --check --offline` passed. The installed-wheel smoke script passed against the source tree, but building an actual distribution failed because Hatchling was unavailable offline. CI defines the isolated wheel installation and metadata checks; these have not yet been executed.
- The release page supplies upstream COCO results and ONNX specifications, but does not explicitly state a separate pretrained-weight licence. Confirm with maintainers before representing the weights as MIT-licensed.
- Run Ruff formatting/checks, full pre-commit, static typing and advisory dependency/security diagnostics before merge. The sandbox could not install those tools. Repository-wide strict Ruff and typing enforcement, complete composed training configuration, comprehensive docstrings, and further trainer decomposition remain incremental follow-up work.
- CUDA/mixed-precision testing, real-release numerical parity, and full COCO evaluation remain unverified. Linux fork-worker warnings remain, and exact reproducibility across worker processes, hardware or resumed augmentation buffers is not guaranteed.
