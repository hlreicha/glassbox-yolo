import json
import warnings
from pathlib import Path

import torch

from ..config import SimplifiedConfig
from ..core.logger import log_info
from ..core.model import SimplifiedDetectionModel
from ..core.modules.detect import Detect
from ..weights import ARTIFACTS, RELEASE_TAG, pretrained_identifier, resolve_weights


def resolve_model_cfg(cfg_path: str | Path) -> str:
    p = Path(cfg_path)
    if p.exists():
        return str(p)
    if p.is_absolute():
        # Try progressively shorter suffixes relative to cwd
        parts = p.parts[1:]
        for i in range(len(parts)):
            candidate = Path(*parts[i:])
            if candidate.exists():
                log_info("resolved model cfg '%s' -> '%s'", cfg_path, candidate)
                return str(candidate)
    packaged = Path(__file__).resolve().parents[1] / "model_config" / p.name
    if packaged.exists():
        log_info("model cfg '%s' not found, using packaged '%s'", cfg_path, packaged)
        return str(packaged)
    raise FileNotFoundError(
        f"Model config not found: '{cfg_path}'. "
        "Pass an explicit model_cfg path or ensure the file exists relative to cwd."
    )


def load_pt_model(
    checkpoint: str | Path,
    imgsz: int | None = None,
    use_ema: bool = False,
    model_cfg: str | Path | None = None,
) -> tuple[SimplifiedDetectionModel, SimplifiedConfig, int]:
    """Restore a detector using the same architecture checks as inference."""
    from .checkpoint import load_model_from_checkpoint

    loaded = load_model_from_checkpoint(checkpoint, use_ema=use_ema, model_cfg=model_cfg)
    return loaded.model, loaded.config, imgsz if imgsz is not None else loaded.config.imgsz


def export_onnx(
    checkpoint: str | Path,
    output: str | Path | None = None,
    imgsz: int | None = None,
    opset: int = 12,
    dynamic: bool = False,
    batch: int = 1,
    simplify: bool = False,
    fuse: bool = True,
    use_ema: bool = False,
    device: str = "cpu",
    model_cfg: str | Path | None = None,
) -> Path:
    """Export decoded detector outputs and attach YOLO metadata to the ONNX model."""
    from .checkpoint import load_model_from_checkpoint

    identifier = pretrained_identifier(checkpoint)
    checkpoint = resolve_weights(checkpoint)
    official_names = {asset.filename for asset in ARTIFACTS.values()}
    if output is None:
        if identifier is not None:
            output = Path(f"{identifier.value}.onnx")
        elif checkpoint.parent.resolve().name == RELEASE_TAG and checkpoint.name in official_names:
            output = Path(checkpoint.with_suffix(".onnx").name)
        else:
            output = checkpoint.with_suffix(".onnx")
    else:
        output = Path(output)
    # Do not let an export replace an official cache artifact or its input checkpoint.
    resolved_output = output.resolve()
    if resolved_output == checkpoint.resolve() or (
        resolved_output.parent.name == RELEASE_TAG and resolved_output.name in official_names
    ):
        raise ValueError("Choose an output outside the official pretrained weight cache and input checkpoint.")
    loaded = load_model_from_checkpoint(checkpoint, use_ema=use_ema, model_cfg=model_cfg, export = True)
    model, config = loaded.model, loaded.config
    imgsz = imgsz if imgsz is not None else config.imgsz
    key = loaded.weights_key

    # tracing dynamic shapes on cuda is flaky
    if dynamic:
        device = "cpu"
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    model.eval().float()
    if fuse:
        model.fuse()

    detect = None
    for m in model.modules():
        if isinstance(m, Detect):
            m.export = True
            m.dynamic = bool(dynamic)

            detect = m

    nc = int(getattr(model, "number_of_classes", None) or config.extra.get("nc", 80))
    names = loaded.names

    dummy = torch.zeros(batch, 3, imgsz, imgsz, device=device)
    # warm up the anchor cache before tracing
    with torch.no_grad():
        model(dummy)
        model(dummy)

    axes = None
    if dynamic:
        axes = {
            "images": {0: "batch", 2: "height", 3: "width"},
            "output0": {0: "batch", 2: "anchors"},
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model,
            dummy,
            str(output),
            opset_version=opset,
            do_constant_folding=True,
            input_names=["images"],
            output_names=["output0"],
            dynamic_axes=axes,
            dynamo=False,
        )

    stride = detect.stride.tolist() if detect is not None else [8, 16, 32]
    meta = {
        "task": "detect",
        "nc": nc,
        "names": names,
        "imgsz": [imgsz, imgsz],
        "stride": stride,
        "batch": batch,
        "weights": key,
    }
    write_metadata(output, meta)

    if simplify:
        run_simplify(output)

    log_info("onnx written to %s (opset=%d dynamic=%s weights=%s)", output, opset, dynamic, key)
    return output


def write_metadata(path: Path, meta: dict[str, object]) -> None:
    """Attach export metadata to an ONNX model."""
    try:
        import onnx
    except ImportError:
        return
    m = onnx.load(str(path))
    for k, v in meta.items():
        e = m.metadata_props.add()
        e.key = str(k)
        e.value = v if isinstance(v, str) else json.dumps(v)
    onnx.save(m, str(path))


def run_simplify(path: Path) -> None:
    """Simplify the exported graph using an installed ONNX simplifier."""
    try:
        import onnx
    except ImportError:
        log_info("onnx not installed, can't simplify")
        return

    try:
        import onnxslim

        m = onnxslim.slim(str(path))
    except ImportError:
        try:
            from onnxsim import simplify
        except ImportError:
            log_info("neither onnxslim nor onnxsim installed, skipping simplify")
            return
        m = onnx.load(str(path))
        m, ok = simplify(m)
        if not ok:
            log_info("onnxsim returned failure, keeping original")
            return

    onnx.save(m, str(path))
    log_info("simplified %s", path)
