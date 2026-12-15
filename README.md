# Glassbox YOLO

I built Glassbox YOLO from scratch so I could change the detector, train it, and see what changed. The backbone, neck, heads and loss are all in this repo. You can also use it to run predictions or export a trained model to ONNX.

[Installation](#installation) · [Quick start](#quick-start) · [Python API](#python-api) · [Models](#models) · [Auxiliary branches](#auxiliary-branches) · [Training](#training) · [Pretrained weights](#pretrained-yolo11-weights) · [Validation](#validation) · [Predict](#predict) · [Export](#export)

## Installation

Glassbox YOLO runs on Python 3.10 through 3.13. You can install it with [uv](https://docs.astral.sh/uv/) without cloning the repo.

If you already have a uv project, add the package.

```bash
uv add glassbox-yolo
```

If you're starting a new project, this sets one up with Python 3.13.

```bash
uv init --python '>=3.13,<3.14' my-vision-app
cd my-vision-app
uv add glassbox-yolo
```

If you need ONNX export, install the export extra instead.

```bash
uv add 'glassbox-yolo[export]'
```

With pip, activate your virtual environment first.

```bash
python -m pip install glassbox-yolo
```

### CPU and CUDA environments

The default install gets PyTorch from PyPI. For a CPU-only environment on Linux or Windows, use the CPU build of PyTorch.

```bash
uv venv --python 3.13
uv pip install --torch-backend cpu glassbox-yolo
uv run --no-sync glassbox-yolo --help
```

Use `'glassbox-yolo[export]'` in the install command if you need ONNX export. On macOS, use the native PyPI PyTorch wheels. For a CUDA-enabled or CPU-only **uv project** with a reproducible lockfile, configure the appropriate PyTorch index and sources for `torch` and `torchvision` in your application's `pyproject.toml` following the [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/), then use `uv add` normally.

The examples below assume an installation managed by `uv add`. If you installed into a dedicated environment with `uv pip`, use `uv run --no-sync` instead of `uv run`, or activate the environment and invoke the commands directly.

## Quick start

### Command line

Try YOLO11n on one image. The first run downloads the weights and caches them for next time.

```bash
uv run glassbox-yolo predict --weights yolo11n --source image.jpg
```

Annotated images are saved to `runs/predict/exp` by default.

| Command | Purpose |
|---|---|
| `glassbox-yolo predict` | Run inference on images |
| `glassbox-yolo train` | Train or fine-tune a detector |
| `glassbox-yolo val` | Evaluate a checkpoint on a dataset |
| `glassbox-yolo export` | Export a PyTorch checkpoint to ONNX |
| `glassbox-yolo download` | Download and verify official pretrained artifacts |

Use `uv run glassbox-yolo --help` for available commands and `uv run glassbox-yolo train --help` (or the relevant subcommand) for options.

### Python

Save this as `inference.py` next to `image.jpg`.

```python
from glassbox_yolo import GlassboxYOLO

model = GlassboxYOLO.from_pretrained("yolo11n")
results = model.predict("image.jpg")
```

Then run the script.

```bash
uv run python inference.py
```

The Python API returns detections in memory, without saving annotated images or label files. The same loaded model can be reused for subsequent requests.

## Python API

Use `GlassboxYOLO` to load a checkpoint once and predict, fine-tune, validate or export it.

### Load a model

```python
from glassbox_yolo import GlassboxYOLO

model = GlassboxYOLO.from_pretrained("yolo11n", device="auto")
class_names = model.names
```

Use `yolo11n` or `yolo11s` for the official weights. To load your own checkpoint, pass its path.

```python
from pathlib import Path

from glassbox_yolo import GlassboxYOLO

model = GlassboxYOLO(Path("models/best.pt"), device="cpu")
```

Both constructors accept a local checkpoint or a pretrained identifier. `device="auto"` selects CUDA when available, otherwise CPU; use `device="cpu"` or `device="cuda:0"` for explicit placement. EMA weights are preferred when available; set `use_ema=False` to load raw weights. The `names` property returns a copy of the class-ID-to-name mapping.

### Predict on images and batches

```python
from glassbox_yolo import GlassboxYOLO, InferenceConfig

model = GlassboxYOLO.from_pretrained("yolo11n")
options = InferenceConfig(imgsz=640, conf=0.25, iou=0.45, max_det=300, batch_size=8)
results = model.predict(["first.jpg", "second.jpg"], options=options)

for result in results:
    height, width = result.image_shape
    for detection in result.detections:
        x1, y1, x2, y2 = detection.xyxy
        confidence = detection.confidence
        class_id = detection.class_id
        class_name = detection.class_name
```

`predict()` accepts one image, a list of images of different types, or a batch in a 4-D array or tensor.

| Input | Requirements |
|---|---|
| `str` / `Path` | Local image file |
| `PIL.Image.Image` | Converted to RGB |
| `numpy.ndarray` | HWC or BHWC, three BGR channels, `uint8` in `[0, 255]` |
| `torch.Tensor` | CHW or BCHW, three RGB channels, `uint8` in `[0, 255]` or finite floats in `[0, 1]` |
| Sequence | One supported single-image input per element |

You can pass an OpenCV frame and a PIL image in the same list. Neither needs to be written to disk.

```python
import cv2
from PIL import Image

from glassbox_yolo import GlassboxYOLO

model = GlassboxYOLO.from_pretrained("yolo11n")
frame = cv2.imread("image.jpg")
if frame is None:
    raise ValueError("Could not read image.jpg")
with Image.open("image.jpg") as image:
    results = model.predict([frame, image])
```

Images are resized/letterboxed and processed in batches of up to `batch_size`, with detections mapped back to each original image. Results retain input order. `predict()` always returns a list, even for a single image; an image with no detections has an empty detection tuple.

#### Inference options

Pass an `InferenceConfig` to `options` to change these defaults.

| Field | Default | Purpose |
|---|---|---|
| `imgsz` | `None` | Use the checkpoint image size, or supply a positive multiple of 32 |
| `conf` | `0.25` | Confidence threshold in `[0, 1]` |
| `iou` | `0.45` | IoU threshold for non-maximum suppression in `[0, 1]` |
| `max_det` | `300` | Maximum detections per image |
| `batch_size` | `8` | Maximum images per forward pass |

#### Detection results

Each `DetectionResult` holds the original `(height, width)` and a tuple of detections. Both result types are frozen, slotted dataclasses. Each detection has four fields.

| Field | Type | Meaning |
|---|---|---|
| `xyxy` | `tuple[float, float, float, float]` | Bounding box in original-image pixel coordinates `(x1, y1, x2, y2)` |
| `confidence` | `float` | Detection confidence |
| `class_id` | `int` | Numeric class ID |
| `class_name` | `str` | Class name (or numeric ID as a string if unavailable) |

Use `asdict` if you need plain dictionaries.

```python
from dataclasses import asdict

payload = [asdict(result) for result in results]
```

### Fine-tune a pretrained model

Use a validated `SimplifiedConfig`, a mapping, or a path to a training JSON file. The dataset YAML and annotations must already exist; see [Training](#training) for the dataset layout and configuration fields.

```python
from glassbox_yolo import GlassboxYOLO, SimplifiedConfig

model = GlassboxYOLO.from_pretrained("yolo11n", device="auto")
config = SimplifiedConfig(
    model="yolo11.yaml",
    data="datasets/custom.yaml",
    epochs=50,
    batch_size=16,
    workers=0,
    imgsz=640,
    project="runs",
    name="custom",
    seed=42,
    export_onnx=False,
    extra={"nc": 2},
)
training = model.train(config)

if training.best_model is not None:
    fine_tuned = GlassboxYOLO.from_pretrained(training.best_model, device="auto")
```

`train()` starts a separate run from the loaded checkpoint on the same device, using your `use_ema` choice. It leaves the original model alone. Set `extra.nc` to your class count. The result includes epochs, losses, metrics and paths to any saved checkpoints. Load one of those checkpoints to use the new weights.

For config-driven training, set `pretrained_use_ema` to `false` to start from raw weights. `do_ema` controls EMA during training, not which weights you start from. To train from scratch, leave `pretrained` unset and use the CLI or `SimplifiedYoloPipeline`. The example uses `workers=0`. On platforms that spawn worker processes, put training inside a main guard before increasing `workers`.

### Validate a model

```python
from glassbox_yolo import GlassboxYOLO

model = GlassboxYOLO.from_pretrained("runs/custom/train/weights/best.pt")
metrics = model.validate(data="datasets/custom.yaml", batch=8, workers=0)
```

Validation evaluates the checkpoint on the YAML's `val` split and returns a dictionary of metrics, including loss, precision, recall and mAP. The dataset class mapping must match the checkpoint. Passing `workers=0` runs data loading in the main process, which is useful for scripts or interactive environments.

### Export to ONNX

Install the export extra with `uv add 'glassbox-yolo[export]'` first. Then load the checkpoint you want to export.

```python
from glassbox_yolo import GlassboxYOLO

model = GlassboxYOLO.from_pretrained("runs/custom/train/weights/best.pt")
onnx_path = model.export(format="onnx", output="runs/custom/model.onnx", imgsz=640)
```

`export()` returns a `Path` to the exported model. It supports options such as `opset`, `dynamic`, `batch`, `simplify` and `use_ema`; it exports the checkpoint rather than mutating the loaded detector. ONNX execution is handled by an external runtime.

### Public API reference

| Public symbol | Purpose |
|---|---|
| `GlassboxYOLO` | Load a detector; `predict`, `train`, `validate`, `export`, `names`, `create_predictor` |
| `InferenceConfig` | Validated prediction settings |
| `DetectionResult`, `Detection` | Immutable structured inference output |
| `TrainingResult` | Fine-tuning summary and checkpoint paths |
| `SimplifiedConfig`, `load_config` | Validated training configuration and JSON/mapping loader |
| `SimplifiedYoloPipeline`, `run_training` | Lower-level training workflow, including training from scratch |
| `download_weights`, `resolve_weights` | Download, cache and resolve model artifacts |
| `PretrainedModel`, `WeightFormat` | Supported official model IDs and artifact formats |
| `WeightLoadingPolicy`, `WeightLoadReport` | Checkpoint loading policies and reports |

The [examples directory](examples/) contains additional usage patterns. Library users can configure standard Python logging to integrate model operations with their application's logging.

## Models

Set `model` to `yolo11n.yaml`, `yolo11s.yaml`, `yolo11m.yaml`, `yolo11l.yaml`, `yolo11x.yaml` or the path to your own architecture. The original `yolo11.yaml` defaults to nano. Use the named presets for medium, large and extra-large so you get the right C3k blocks and channel widths. Official weights are available for nano and small.

For YOLOv8 detection, set `model` to `yolov8n.yaml`, `yolov8s.yaml`, `yolov8m.yaml`, `yolov8l.yaml`, or `yolov8x.yaml`. `yolov8.yaml` defaults to nano. To train from scratch, leave `pretrained` unset; these presets do not download YOLOv8 weights.

### Auxiliary branches

I use `model.aux` when I want a second path through the network during training. It can be a single head, or it can grab features from the backbone and neck and pass them through its own layers. You can build a YOLOv9-style branch this way. There isn't a full YOLOv9 preset. End the branch with `Detect` or `DetectV8` because the trainer uses its last output for the aux loss.

In [YOLO11n](src/glassbox_yolo/model_config/yolo11n.yaml), I kept P3/P4/P5 for the main head and used P2/P3/P4 for the aux head. Both see the same labels, but each assigns targets on its own grids. Validation and prediction use the main head's detections. ONNX export leaves the aux branch out.

To try it, set `model` to `yolo11n.yaml` in your training JSON. Use `yolo11.yaml` for the same nano model without aux. If you're adding a branch to a main-only checkpoint, set `use_model_config` to `true` and `weight_loading_policy` to `partial`. This loads matching weights and lets the new layers start from scratch. The default `transfer` policy rejects missing layers.

To build your own branch, start with [main-only nano](src/glassbox_yolo/model_config/yolo11.yaml). Keep its backbone and head, which take up layers 0 through 23. Add `aux` alongside `head` under `model`. Here I start at P2, downsample to P3 and join it with layer 16, then do the same at P4 with layer 19.

```yaml
model:
  # Keep the existing backbone and head here.
  aux:
    - Conv:   {is_aux: true, from_idx: 2,  num_of_repeats: 1, args: [128, 3, 1]}  # 24 takes main P2
    - Conv:   {is_aux: true, from_idx: [], from_aux_idx: -1, num_of_repeats: 1, args: [256, 3, 2]}  # 25 downsamples to P3
    - Concat: {is_aux: true, from_idx: 16, from_aux_idx: -1, num_of_repeats: 1, args: [1]}  # 26 joins both P3 features
    - Conv:   {is_aux: true, from_idx: [], from_aux_idx: -1, num_of_repeats: 1, args: [512, 3, 2]}  # 27 downsamples to P4
    - Concat: {is_aux: true, from_idx: 19, from_aux_idx: -1, num_of_repeats: 1, args: [1]}  # 28 joins both P4 features
    - Detect: {is_aux: true, from_idx: [], from_aux_idx: [24, 26, 28], num_of_repeats: 1, strides: [4, 8, 16], args: []}
```

Point `model` in your training JSON at the edited YAML. Set `is_aux` to `true` on every aux layer. `from_idx` reads from the main model and `from_aux_idx` reads from the aux branch. The numbers refer to layers in the whole model. When you use both, the main features come first. Use an empty `from_idx` if you only want aux features. `-1` takes the last output on that branch, or the input image if the branch hasn't run yet.

The trainer uses `main_loss + aux_lambda * aux_loss`. These are the defaults for P2/P3/P4. If you change which features the head takes, list their strides in the same order in the model YAML and in `extra.aux_loss.strides`.

```json
{
  "model": "yolo11n.yaml",
  "data": "datasets/custom.yaml",
  "aux_lambda": 0.25,
  "extra": {"aux_loss": {"strides": [4, 8, 16]}}
}
```

Other loss settings inherit the main head's `extra` values unless overridden in `extra.aux_loss` (for example, `topk`). During CUDA training the auxiliary head recomputes box and class branch activations during backward to reduce peak VRAM.

## Augmentation

Set these in your training config.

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
- Dataset filtering with `classes_to_ignore` and `single_class`
- ONNX export at end of training (optional)

## Training

Training configurations are JSON files; dataset definitions are YAML files. Create them in your own application's working directory. You do not need the repository's `train_configs` directory or a separate copy of the architecture YAML.

### Prepare a dataset

This example keeps the images and labels in separate folders under `datasets`.

```text
my-vision-app/
├── datasets/
│   ├── custom.yaml
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── train.json
└── pyproject.toml
```

Save this as `datasets/custom.yaml` and replace the example class names with yours.

```yaml
path: .
train: images/train
val: images/val
nc: 2
names:
  0: widget
  1: component
```

Dataset paths are relative to the YAML file's directory. Give each image a label file with the same stem. Write one object per line as `class_id center_x center_y width height` using normalized coordinates. Fill in both the train and val splits before starting a run.

### Create a training configuration

The training `imgsz` sets the reference image size for initializing each detection head's classification bias. It does not fix the input dimensions at inference.

Save this as `train.json`.

```json
{
    "model": "yolo11.yaml",
    "data": "datasets/custom.yaml",
    "pretrained": "yolo11n",
    "project": "runs",
    "name": "custom",
    "epochs": 50,
    "batch_size": 16,
    "workers": 0,
    "imgsz": 640,
    "device": "auto",
    "seed": 42,
    "export_onnx": false,
    "extra": {
        "nc": 2
    }
}
```

This fine-tunes the official nano checkpoint for the two example classes. Use `workers=0` for single-process data loading, or increase it for parallel loading. Adjust the class count, dataset paths and training options for your data. Remove `pretrained` (or set it to `null`) to train from scratch with the configured architecture. Set `export_onnx` to `true` if the export extra is installed and you want automatic export after training.

```bash
uv run glassbox-yolo train --config train.json
```

You can override the JSON settings for one run from the command line.

```bash
uv run glassbox-yolo train --config train.json \
    --weights yolo11s \
    --epochs 100 \
    --batch 32 \
    --imgsz 640 \
    --device cuda:0
```

To resume the original `custom` run, use `--resume`.

```bash
uv run glassbox-yolo train --config train.json --resume
```

Use `--resume-from` to pick a checkpoint yourself.

```bash
uv run glassbox-yolo train --config train.json --resume-from runs/custom/train/weights/last.pt
```

## Pretrained YOLO11 weights

The official [pretrained-weights-v2 release](https://github.com/hlreicha/glassbox-yolo/releases/tag/pretrained-weights-v2)
provides PyTorch checkpoints and ONNX exports for YOLO11n and YOLO11s, trained from scratch on COCO.
Pass the model name instead of a file path and the first run downloads and caches the PyTorch weights.

```bash
uv run glassbox-yolo predict --weights yolo11n --source path/to/image.jpg
uv run glassbox-yolo val --weights yolo11s --data path/to/coco.yaml
uv run glassbox-yolo train --config train.json --weights yolo11s
uv run glassbox-yolo export --weights yolo11n --ema --output runs/yolo11n.onnx
```

Use `download` if you just want the files.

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

You can also download the files from Python.

```python
from glassbox_yolo import download_weights, resolve_weights

checkpoint = download_weights("yolo11n")
onnx_path = download_weights("yolo11s", "onnx")
local = resolve_weights("/path/to/custom.pt")
```

The `predict`, `val`, `train` and `export` commands expect PyTorch checkpoints; downloaded ONNX models are intended for external ONNX runtimes.
An existing local file takes precedence over a bare model identifier, and local checkpoints continue to work without network access.
`Path` objects passed to the Python resolver always refer to local files. The resume option remains local-only.

These COCO val2017 numbers come from the pretrained release. They use the best PyTorch EMA weights at image size 640.

| Model | mAP50 (%) | mAP50-95 (%) |
|---|---|---|
| YOLO11n | 54.24 | 38.31 |
| YOLO11s | 62.71 | 45.32 |

The published ONNX models accept fixed FP32 RGB inputs of shape `(1, 3, 640, 640)` normalized to `[0, 1]`; outputs require NMS. ONNX exports of both are also on the release page ([pretrained_yolo11n.onnx](https://github.com/hlreicha/glassbox-yolo/releases/download/pretrained-weights-v2/pretrained_yolo11n.onnx), [pretrained_yolo11s.onnx](https://github.com/hlreicha/glassbox-yolo/releases/download/pretrained-weights-v2/pretrained_yolo11s.onnx)) if you just want to run inference without training.

You can pick the initial weights from the CLI. The official names select the matching scale (`n` or `s`). Set `use_model_config` to `true` to use your own architecture instead. If a local checkpoint doesn't include its architecture, make sure the YAML scale matches the weights.

```bash
uv run glassbox-yolo train --config train.json \
    --weights yolo11s
```

For custom datasets, set `extra.nc` to your class count. The default `transfer` policy allows shape mismatches only in the detection head's classification branch. Use `strict` for an exact match or `partial` to load only matching tensors when changing architectures. Both `strict` and `transfer` reject missing backbone weights.

## Training configuration reference

An expanded example including optimizer, augmentation and export settings. This example enables automatic ONNX export, so install the `export` extra or change `export_onnx` to `false`.

```json
{
    "model": "yolo11.yaml",
    "data": "datasets/custom.yaml",
    "project": "runs",
    "name": "custom",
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
    "export_simplify": false,
    "extra": {"nc": 2}
}
```

## Validation

Run `val` to get loss, precision, recall, mAP50 and mAP50-95. It uses the same validator as training.

```bash
uv run glassbox-yolo val --weights runs/custom/train/weights/best.pt \
    --data datasets/custom.yaml --per-class
```

The dataset YAML only needs a `val` split. Set `--batch`, `--imgsz`, `--device` or `--workers` to change how validation runs. Use `--json <file>` to save metrics or `--no-ema` to evaluate raw weights.

## Predict

Pass an image or a folder to `--source`. The command saves annotated copies under `--output`.

```bash
uv run glassbox-yolo predict --weights yolo11n \
    --source path/to/images --output runs/predict/exp --conf 0.25
```

Use `--save-txt` for YOLO labels with a confidence column. You can also set `--iou`, `--imgsz`, `--max-det`, `--device` and `--no-ema`.

Both commands rebuild the model from the checkpoint. The model scale (n/s/m/l/x) is detected from the weights when using the bundled multi-scale architecture.

## Export

Install the export extra with `uv add 'glassbox-yolo[export]'`. Training exports to ONNX by default. Set `export_onnx` to `false` if you don't need it. You can also export a checkpoint yourself.

```bash
uv run glassbox-yolo export --weights runs/custom/train/weights/best.pt \
    --ema --output runs/custom/model.onnx
```

Pass the saved training config to reuse that run's settings.

```bash
uv run glassbox-yolo export --config runs/custom/train/training_config.json
```

## Checkpoint safety and dataset caching

Checkpoint loading uses restricted PyTorch deserialization by default. Only load checkpoints from trusted sources. Official pretrained weights are verified against the release's SHA-256 digests.

Dataset label caches are stored as versioned JSON. Dataset configuration, image paths and metadata, and annotation contents are fingerprinted; edited or removed annotations and changed image metadata cause a rescan. Do not modify datasets during active training.

The package uses standard Python logging. The CLI configures console logging; applications using the Python API can configure their own logging handlers.

## Reproducibility and resume

Set `seed` in the training configuration to seed Python, NumPy and PyTorch before model construction and training. Checkpoints save the available RNG states, optimizer, scheduler, AMP scaler and early-stopping state. Resume requires an existing training checkpoint containing optimizer and scheduler state; a missing checkpoint is an error, not a new run. Use `--resume` for the run's `last.pt`, or `--resume-from path/to/last.pt` for an explicit path.

Exact numerical reproducibility across CUDA devices, library versions, worker processes or resumed augmentation buffers is not guaranteed.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, tests and release verification. See [SECURITY.md](SECURITY.md) for reporting vulnerabilities.

## License

The source code is MIT-licensed; see [LICENSE](LICENSE). The upstream pretrained release does not state a separate weight licence. Confirm permitted weight usage with the maintainers for deployments that require an explicit model-artifact licence.
