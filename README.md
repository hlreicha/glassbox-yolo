# Glassbox YOLO

An MIT-licensed YOLO implementation for training, validation, inference and ONNX export. The pipeline is implemented from scratch to make each part of the detection workflow understandable and configurable.

## Models

The model architecture is defined by a YAML configuration. The bundled `yolo11.yaml` supports the n/s/m/l/x scales through its `scale` field. Refer to it by filename in the training configuration, or supply a path to a custom architecture. Official pretrained weights are available for the n and s scales.

## Install

Glassbox YOLO supports Python 3.10–3.13, with Python 3.13 as the default development interpreter. Install [uv](https://docs.astral.sh/uv/) and run the following commands from the repository root:

```bash
uv python install 3.13
uv sync --extra export
uv run glassbox-yolo --help
```

For CPU-only installations (including CI), install the appropriate PyTorch wheels before the project:

```bash
uv venv --python 3.13
uv pip install 'torch>=2.6,<3' 'torchvision>=0.21,<1' --index-url https://download.pytorch.org/whl/cpu
uv pip install -e '.[test,export]'
uv run --no-sync glassbox-yolo --help
```

## Quick start

Run object detection with the official YOLO11n checkpoint. The weights are downloaded and cached automatically on first use:

```bash
uv run glassbox-yolo predict --weights yolo11n --source path/to/image.jpg
```

Annotated images are saved to `runs/predict/exp` by default.

All workflows use the `glassbox-yolo` CLI:

| Command | Purpose |
|---|---|
| `glassbox-yolo train` | Train or fine-tune a detector |
| `glassbox-yolo val` | Evaluate a checkpoint on a dataset |
| `glassbox-yolo predict` | Run inference on images |
| `glassbox-yolo export` | Export a PyTorch checkpoint to ONNX |
| `glassbox-yolo download` | Download and verify official pretrained artifacts |

Use `uv run glassbox-yolo --help` for available commands and `uv run glassbox-yolo train --help` (or the relevant subcommand) for options.

For CPU-only environments installed using the `uv pip` commands above, use `uv run --no-sync` in place of `uv run` throughout the examples to preserve the selected PyTorch build.

## Augmentation

Controlled per-run via the train config:

| Parameter | Description |
|---|---|
| `mosaic` | Mosaic probability (0.0–1.0) |
| `hsv_h/s/v` | HSV color jitter |
| `fliplr` / `flipud` | Horizontal / vertical flip probability |
| `translate` | Translation fraction |
| `scale` | Scale jitter |
| `degrees` | Rotation degrees |
| `shear` | Shear degrees |
| `perspective` | Perspective distortion |
| `close_mosaic` | Disable mosaic for last N epochs |
| `rect` | Rectangular training |
| `do_letterbox` | Letterbox resizing |

## Features

- EMA (exponential moving average) of model weights
- Cosine LR schedule or flat LR decay
- Gradient accumulation
- Auto batch-size scaling via `reference_batch_size`
- Early stopping via `patience`
- Resume from `last.pt` or a specific checkpoint
- Layer freezing via `freeze`
- Multi-scale training via `multi_scale`
- Dataset filtering: `classes_to_ignore`, `single_class`
- ONNX export at end of training (optional)

## Training

Training configurations are JSON files; dataset definitions are YAML files. Copy the bundled example to create a configuration for your dataset:

```bash
cp train_configs/coco.json train_configs/my_config.json
```

Set `data` to your dataset YAML, adjust `project`, `name`, and `extra.nc` for your run, and review the training parameters before starting.

```bash
uv run glassbox-yolo train --config train_configs/my_config.json
```

CLI overrides:

```bash
uv run glassbox-yolo train --config train_configs/my_config.json \
    --weights yolo11n \
    --epochs 100 \
    --batch 32 \
    --imgsz 640 \
    --device cuda:0 \
    --name my_run
```

Resume training:

```bash
# auto-detect last.pt
uv run glassbox-yolo train --config train_configs/my_config.json --resume

# explicit checkpoint
uv run glassbox-yolo train --config train_configs/my_config.json --resume-from runs/my_project/my_run/train/weights/last.pt
```

### Pretrained YOLO11 weights

The official [pretrained-weights-v2 release](https://github.com/hlreicha/glassbox-yolo/releases/tag/pretrained-weights-v2)
provides PyTorch checkpoints and ONNX exports for YOLO11n and YOLO11s, trained from scratch on COCO.
Pass a model identifier instead of a local checkpoint path to download and cache the official PyTorch weights on first use:

```bash
uv run glassbox-yolo predict --weights yolo11n --source path/to/image.jpg
uv run glassbox-yolo val --weights yolo11s --data path/to/coco.yaml
uv run glassbox-yolo train --config train_configs/my_config.json --weights yolo11s
uv run glassbox-yolo export --weights yolo11n --ema --output runs/yolo11n.onnx
```

To prefetch assets explicitly, without starting training or inference:

```bash
uv run glassbox-yolo download yolo11n
uv run glassbox-yolo download yolo11s --format onnx
uv run glassbox-yolo download --all --format pt
uv run glassbox-yolo download --all  # both models, both formats
```

Every official artifact is checked against the SHA-256 digest published on the
[release assets page](https://github.com/hlreicha/glassbox-yolo/releases/expanded_assets/pretrained-weights-v2).
Downloads use temporary files and atomic replacement; cached files are reverified before reuse.
The default cache is the platform user cache (on Linux, `~/.cache/glassbox-yolo/weights/pretrained-weights-v2/`).
Set `GLASSBOX_YOLO_CACHE_DIR` to override the cache root or pass `--cache-dir` to the download command.
For air-gapped use, prefetch the assets into a shared cache, then set `GLASSBOX_YOLO_OFFLINE=1`.
The download command also supports `--offline` to verify cached assets without making network requests.
An absent or corrupted artifact fails explicitly in offline mode. No weights are downloaded during installation or import.

```bash
export GLASSBOX_YOLO_CACHE_DIR=/path/to/model-cache
uv run glassbox-yolo download yolo11n
GLASSBOX_YOLO_OFFLINE=1 uv run glassbox-yolo predict --weights yolo11n --source path/to/image.jpg
```

Python API:

```python
from glassbox_yolo import download_weights, resolve_weights
from glassbox_yolo.engine.checkpoint import load_model_from_checkpoint

checkpoint = download_weights("yolo11n")
onnx_path = download_weights("yolo11s", "onnx")
local = resolve_weights("/path/to/custom.pt")
loaded = load_model_from_checkpoint("yolo11n", device="cpu")
```

The `predict`, `val`, `train` and `export` commands expect PyTorch checkpoints; downloaded ONNX models are intended for external ONNX runtimes.
An existing local file takes precedence over a bare model identifier, and local checkpoints continue to work without network access.
`Path` objects passed to the Python resolver always refer to local files. The resume option remains local-only.

COCO val2017 results at image size 640, using the best PyTorch EMA weights:

| Model | mAP50 (%) | mAP50-95 (%) |
|---|---|---|
| YOLO11n | 54.24 | 38.31 |
| YOLO11s | 62.71 | 45.32 |

ONNX exports of both are also on the release page ([pretrained_yolo11n.onnx](https://github.com/hlreicha/glassbox-yolo/releases/download/pretrained-weights-v2/pretrained_yolo11n.onnx), [pretrained_yolo11s.onnx](https://github.com/hlreicha/glassbox-yolo/releases/download/pretrained-weights-v2/pretrained_yolo11s.onnx)) if you just want to run inference without training.

Example config for starting from YOLO11n:

```json
{
    "model": "yolo11.yaml",
    "data": "path/to/dataset.yaml",
    "pretrained": "yolo11n",
    "project": "trained_models/my_project",
    "name": "my_yolo11n_run",
    "epochs": 100,
    "batch_size": 32,
    "imgsz": 640,
    "device": "auto",
    "extra": {
        "nc": 80,
        "reg_max": 16,
        "strides": [8, 16, 32]
    }
}
```

Then train normally:

```bash
uv run glassbox-yolo train --config train_configs/my_config.json
```

You can also override the initial weights from the CLI. Official identifiers select the matching architecture scale (`n` or `s`). Set `"use_model_config": true` in the JSON configuration to intentionally use your own architecture instead. When supplying a local checkpoint without embedded architecture metadata, ensure the YAML scale matches the weights.

```bash
uv run glassbox-yolo train --config train_configs/my_config.json \
    --weights yolo11s
```

For custom datasets, set `extra.nc` to the number of classes in your dataset. The loader copies compatible pretrained tensors and skips or slices tensors that do not match the target class count.

### Config fields

```json
{
    "model": "yolo11.yaml",
    "data": "path/to/dataset.yaml",
    "project": "runs/my_project",
    "name": "run1",
    "epochs": 100,
    "batch_size": 16,
    "imgsz": 640,
    "device": "auto",
    "pretrained": "yolo11n",
    "optimizer": "sgd",
    "lr0": 0.01,
    "lrf": 0.01,
    "weight_decay": 5e-4,
    "momentum": 0.937,
    "warmup_epochs": 3.0,
    "patience": 50,
    "do_ema": true,
    "mosaic": 1.0,
    "close_mosaic": 10,
    "export_onnx": true,
    "export_opset": 12,
    "export_dynamic": false,
    "export_simplify": false
}
```

## Validation

Evaluate a checkpoint (loss, precision, recall, mAP50, mAP50-95) with the same code used during training:

```bash
uv run glassbox-yolo val --weights yolo11n \
    --data path/to/dataset.yaml --per-class
```

The `--data` yaml only needs a `val` split. Other options: `--batch`, `--imgsz`, `--device`, `--workers`, `--json <file>` and `--no-ema` (use the raw weights instead of the EMA weights).

## Predict

Run a checkpoint on an image or a folder of images. Annotated copies are written to `--output`:

```bash
uv run glassbox-yolo predict --weights yolo11n \
    --source path/to/images --output runs/predict/exp --conf 0.25
```

Other options: `--iou`, `--imgsz`, `--max-det`, `--device`, `--no-ema` and `--save-txt` (YOLO-format label files with a confidence column).

Both commands rebuild the model from the checkpoint. The model scale (n/s/m/l/x) is detected from the weights when using the bundled multi-scale architecture.

## Export

Install the `export` extra (`uv sync --extra export`) for ONNX export. ONNX export runs automatically at the end of training if `export_onnx` is `true` (default). Set it to `false` when training without the export dependencies. To export a checkpoint manually:

```bash
uv run glassbox-yolo export --weights runs/my_project/my_run/train/weights/best.pt \
    --ema --output runs/my_project/my_run/model.onnx
```

To export using the settings saved with a training run:

```bash
uv run glassbox-yolo export --config runs/my_project/my_run/train/training_config.json
```

## Checkpoint safety and dataset caching

Checkpoint loading uses restricted PyTorch deserialization by default. Only load checkpoints from trusted sources. Official pretrained weights are verified against the release's SHA-256 digests.

Dataset label caches are stored as JSON files. If you edit labels or replace individual images, delete the corresponding `*.cache.json` files before training or validation to ensure the dataset is rescanned.

The package uses standard Python logging. The CLI configures console logging; applications using the Python API can configure their own logging handlers.

## Tests

```bash
uv sync --extra test
uv run pytest
```

The default suite runs on CPU without network access, including simulated downloads and checkpoint reconstruction. It also runs in GitHub Actions on pushes to main and pull requests.

To verify the actual official release assets, their checksums, restricted checkpoint loading and CPU forward passes, opt in to the two live integration tests:

```bash
GLASSBOX_YOLO_TEST_RELEASE=1 OMP_NUM_THREADS=1 uv run pytest -q tests/test_weights.py -k real_upstream_release
```

This downloads all four release assets if absent from the cache (approximately 186 MB total). Use an existing verified cache with `GLASSBOX_YOLO_OFFLINE=1` to avoid network requests. These tests do not run a full COCO benchmark or ONNX Runtime inference.

## Development

```bash
uv run pre-commit install
uv run ruff check --fix .
uv run ruff format .
uv run pre-commit run --all-files
uv run pytest
uv build
```

See [CHANGELOG.md](CHANGELOG.md) for changes and migration notes.

## License

MIT, see [LICENSE](LICENSE).
