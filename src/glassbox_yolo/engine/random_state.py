"""Random number generator initialization and tensor-safe checkpoint state."""

import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch before constructing a training model."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng_state() -> dict[str, Any]:
    """Capture RNG state using only tensors and safe built-in types."""
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python_rng": random.getstate(),
        "numpy_rng": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch_rng": torch.get_rng_state(),
        **({"cuda_rng": torch.cuda.get_rng_state_all()} if torch.cuda.is_available() else {}),
    }


def restore_rng_state(checkpoint: dict[str, Any]) -> None:
    """Restore available RNG states from new or legacy checkpoints."""
    if "python_rng" in checkpoint:
        random.setstate(checkpoint["python_rng"])
    if "numpy_rng" in checkpoint:
        algorithm, keys, position, has_gauss, cached_gaussian = checkpoint["numpy_rng"]
        np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    if "torch_rng" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
    if "cuda_rng" in checkpoint and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
