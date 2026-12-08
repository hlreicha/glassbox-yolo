# Glassbox YOLO

A YOLO training pipeline re-implemented from scratch, mainly to understand and control every part of the process instead of relying on a large framework. It also sidesteps the AGPL-3.0 license, which requires open-sourcing any derivative or networked use of their code.

## Models

The model architecture is defined by a YAML config. The repo ships `yolo/model_config/yolo11.yaml`, which supports the standard n/s/m/l/x scales through its `scale` field. Pretrained weights can be loaded as a starting point.

## Install

Install PyTorch for your platform first, then:

```bash
pip install -e .            # add ".[export]" for ONNX export, ".[test]" for the tests
```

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



Train configs are JSON or YAML files. See `train_configs/` for examples.

```bash
python -m yolo.train --config train_configs/my_config.json
```

To train the [MobileNetV4-Hybrid-Medium + YOLO11n detector](./yolo/model_config/mobilenetv4_hybrid_medium_yolo11n.yaml)
on COCO, set `data` in the [training config](./train_configs/mobilenetv4_hybrid_medium_coco.json) to your COCO dataset YAML and run:

```bash
python -m yolo.train --config train_configs/mobilenetv4_hybrid_medium_coco.json
```

The backbone loads ImageNet weights through `timm` (downloaded on first use unless cached).
The YOLO neck and detection head train from scratch; no YOLO checkpoint is required.

For a smaller convolution-only backbone with the same neck, head, and COCO schedule,
use the [MobileNetV4-Conv-Small training config](./train_configs/mobilenetv4_conv_small_coco.json):

```bash
python -m yolo.train --config train_configs/mobilenetv4_conv_small_coco.json
```

The [Conv-Medium COCO preset](./train_configs/mobilenetv4_conv_medium_coco.json)
uses the stock ImageNet-pretrained convolution-only backbone with the same YOLO11n neck and head.

CLI overrides:

```bash
python -m yolo.train --config train_configs/my_config.json \
    --weights trained_models/pretrain_models/pretrained_yolo11n/train/weights/best.pt \
    --epochs 100 \
    --batch 32 \
    --imgsz 640 \
    --device cuda:0 \
    --name my_run
```

Resume training:

```bash
# auto-detect last.pt
python -m yolo.train --config train_configs/my_config.json --resume

# explicit checkpoint
python -m yolo.train --config train_configs/my_config.json --resume runs/my_project/my_run/train/weights/last.pt
```

### Pretrained YOLO11 weights

YOLO11n and YOLO11s has been pretrained so far. `trained_models/` is not tracked in git, so download the checkpoints from the [pretrained-weights-v2 release](https://github.com/hlreicha/glassbox-yolo/releases/tag/pretrained-weights-v2) and place them at the paths below. Each pretrained checkpoint needs two things specified in the training config:
- The model config YAML (`yolo/model_config/yolo11.yaml`), with `scale` set to match (`n` or `s`)
- A checkpoint (`train/weights/best.pt`)

| Model | Model config | Download | Place at |
|---|---|---|---|
| YOLO11n scratch | `yolo/model_config/yolo11.yaml` (`scale: n`) | [pretrained_yolo11n.pt](https://github.com/hlreicha/glassbox-yolo/releases/download/pretrained-weights-v2/pretrained_yolo11n.pt) | `trained_models/pretrain_models/pretrained_yolo11n/train/weights/best.pt` |
| YOLO11s scratch | `yolo/model_config/yolo11.yaml` (`scale: s`) | [pretrained_yolo11s.pt](https://github.com/hlreicha/glassbox-yolo/releases/download/pretrained-weights-v2/pretrained_yolo11s.pt) | `trained_models/pretrain_models/pretrained_yolo11s/train/weights/best.pt` |

COCO val2017 results at image size 640, using the best PyTorch EMA weights:

| Model | mAP50 (%) | mAP50-95 (%) |
|---|---|---|
| YOLO11n | 54.24 | 38.31 |
| YOLO11s | 62.71 | 45.32 |

ONNX exports of both are also on the release page ([pretrained_yolo11n.onnx](https://github.com/hlreicha/glassbox-yolo/releases/download/pretrained-weights-v2/pretrained_yolo11n.onnx), [pretrained_yolo11s.onnx](https://github.com/hlreicha/glassbox-yolo/releases/download/pretrained-weights-v2/pretrained_yolo11s.onnx)) if you just want to run inference without training.

Example config for starting from YOLO11n:

```json
{
    "model": "yolo/model_config/yolo11.yaml",
    "data": "train_configs/coco128.yaml",
    "pretrained": "trained_models/pretrain_models/pretrained_yolo11n/train/weights/best.pt",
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
python -m yolo.train --config train_configs/my_config.json
```

You can also override the initial weights from the CLI, but keep the `model` field matched to the same scale:

```bash
python -m yolo.train --config train_configs/my_config.json \
    --weights trained_models/pretrain_models/pretrained_yolo11s/train/weights/best.pt
```

For custom datasets, set `extra.nc` to the number of classes in your dataset. The loader copies all compatible pretrained tensors into the new head and skips or slices tensors that do not match the target class count.

### Config fields

```json
{
    "model": "yolo/model_config/yolo11.yaml",
    "data": "train_configs/coco128.yaml",
    "project": "runs/my_project",
    "name": "run1",
    "epochs": 100,
    "batch_size": 16,
    "imgsz": 640,
    "device": "auto",
    "pretrained": "trained_models/pretrain_models/pretrained_yolo11n/train/weights/best.pt",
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
python -m yolo.val --weights trained_models/pretrain_models/pretrained_yolo11n/train/weights/best.pt \
    --data train_configs/coco128.yaml --per-class
```

The `--data` yaml only needs a `val` split. Other options: `--batch`, `--imgsz`, `--device`, `--workers`, `--json <file>` and `--no-ema` (use the raw weights instead of the EMA weights).

## Predict

Run a checkpoint on an image or a folder of images. Annotated copies are written to `--output`:

```bash
python -m yolo.predict --weights trained_models/pretrain_models/pretrained_yolo11n/train/weights/best.pt \
    --source path/to/images --output runs/predict/exp --conf 0.25
```

Other options: `--iou`, `--imgsz`, `--max-det`, `--device`, `--no-ema` and `--save-txt` (YOLO-format label files with a confidence column).

Both commands rebuild the model from the checkpoint. The model scale (n/s/m/l/x) is detected from the weights, so you do not need to edit `scale` in the yaml.

## Export

ONNX export runs automatically at the end of training if `export_onnx: true` (default). To export manually:

```bash
python -m yolo.export_onnx --config ./trained_models/<name>/train/training_config.json
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests run on CPU in a few seconds and also run in GitHub Actions on every push and pull request.

## License

MIT, see [LICENSE](LICENSE).