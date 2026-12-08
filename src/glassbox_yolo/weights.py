"""Resolve local checkpoints and verified, version-pinned pretrained artifacts."""

import hashlib
import os
import tempfile
import time
from dataclasses import dataclass
from enum import Enum
from http.client import HTTPException
from pathlib import Path
from types import MappingProxyType
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from platformdirs import user_cache_path

from .core.logger import log_info, log_warning

RELEASE_TAG = "pretrained-weights-v2"
RELEASE_URL = f"https://github.com/hlreicha/glassbox-yolo/releases/download/{RELEASE_TAG}"
CACHE_ENV = "GLASSBOX_YOLO_CACHE_DIR"
OFFLINE_ENV = "GLASSBOX_YOLO_OFFLINE"
_CHUNK_SIZE = 1024 * 1024


class PretrainedModel(str, Enum):
    """Model identifiers supported by the official release."""

    YOLO11N = "yolo11n"
    YOLO11S = "yolo11s"

    @property
    def scale(self) -> str:
        """Return the architecture scale (not the augmentation scale)."""
        return self.value[-1]


class WeightFormat(str, Enum):
    """Published artifact formats."""

    PT = "pt"
    ONNX = "onnx"


@dataclass(frozen=True, slots=True)
class WeightArtifact:
    """Immutable metadata for a single official release asset."""

    model: PretrainedModel
    format: WeightFormat
    sha256: str

    @property
    def filename(self) -> str:
        """Return the upstream asset filename."""
        return f"pretrained_{self.model.value}.{self.format.value}"

    @property
    def url(self) -> str:
        """Return the pinned release asset URL."""
        return f"{RELEASE_URL}/{self.filename}"


# Published by GitHub on /releases/expanded_assets/pretrained-weights-v2.
ARTIFACTS = MappingProxyType(
    {
        (PretrainedModel.YOLO11N, WeightFormat.PT): WeightArtifact(
            PretrainedModel.YOLO11N,
            WeightFormat.PT,
            "1e5495895a346250a7177a475438782366305fed2200c72552cad31e18daf3a8",
        ),
        (PretrainedModel.YOLO11N, WeightFormat.ONNX): WeightArtifact(
            PretrainedModel.YOLO11N,
            WeightFormat.ONNX,
            "f52191271ddca772e2130d4d8f1ed27f97d415c57c95b522b17ecec86e94b379",
        ),
        (PretrainedModel.YOLO11S, WeightFormat.PT): WeightArtifact(
            PretrainedModel.YOLO11S,
            WeightFormat.PT,
            "eb39d4cea5c90394406e97c25be09cc4848ec43fce18ce41ffcf4406ff25ee90",
        ),
        (PretrainedModel.YOLO11S, WeightFormat.ONNX): WeightArtifact(
            PretrainedModel.YOLO11S,
            WeightFormat.ONNX,
            "5d95a21fae7d69df6d45b6400aa579cf78f7eb4b0aea5ca6d938225c9226a8be",
        ),
    }
)


class WeightDownloadError(RuntimeError):
    """A registered artifact could not be retrieved or verified."""


def cache_directory(cache_dir: str | Path | None = None) -> Path:
    """Return the versioned asset directory, without creating it."""
    root = cache_dir if cache_dir is not None else os.environ.get(CACHE_ENV) or user_cache_path("glassbox-yolo")
    return Path(root).expanduser() / "weights" / RELEASE_TAG


def pretrained_identifier(source: str | Path) -> PretrainedModel | None:
    """Recognise a bare model identifier, giving existing local paths priority."""
    if isinstance(source, Path) or Path(source).expanduser().exists():
        return None
    try:
        return PretrainedModel(source)
    except ValueError:
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_offline(offline: bool | None) -> bool:
    return offline if offline is not None else os.environ.get(OFFLINE_ENV, "").lower() in {"1", "true", "yes", "on"}


def _download_once(artifact: WeightArtifact, target: Path, timeout: float) -> None:
    """Stream to a unique temporary file, verify, then atomically publish."""
    temporary = None
    try:
        request = Request(artifact.url, headers={"User-Agent": "glassbox-yolo/weights"})
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.", suffix=".part", delete=False
        ) as file:
            temporary = Path(file.name)
            digest = hashlib.sha256()
            received = 0
            next_report = 16 * _CHUNK_SIZE
            with urlopen(request, timeout=timeout) as response:
                for chunk in iter(lambda: response.read(_CHUNK_SIZE), b""):
                    file.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    if received >= next_report:
                        log_info("Downloading %s: %.1f MiB", artifact.filename, received / _CHUNK_SIZE)
                        next_report = received + 16 * _CHUNK_SIZE
            if digest.hexdigest() != artifact.sha256:
                raise WeightDownloadError(
                    f"SHA-256 mismatch for {artifact.filename}; refusing to cache unverified bytes."
                )
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, target)
        log_info("Verified %s (%.1f MiB): %s", artifact.filename, received / _CHUNK_SIZE, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def download_weights(
    model: PretrainedModel | str,
    format: WeightFormat | str = WeightFormat.PT,
    *,
    cache_dir: str | Path | None = None,
    offline: bool | None = None,
    timeout: float = 30.0,
    retries: int = 2,
) -> Path:
    """Get a verified official artifact; reuse a valid cache without network I/O.

    Args:
        model: Registered model identifier.
        format: PyTorch checkpoint or ONNX model.
        cache_dir: Cache root; defaults to the environment or platform cache.
        offline: Disallow network access; defaults to GLASSBOX_YOLO_OFFLINE.
        timeout: Socket operation timeout in seconds.
        retries: Additional attempts after a failed download.

    Returns:
        Path to the verified artifact.

    Raises:
        WeightDownloadError: If an artifact is missing offline or cannot be verified.
        ValueError: If the model, format, timeout or retry count is invalid.
    """
    if timeout <= 0 or retries < 0:
        raise ValueError("timeout must be positive and retries non-negative")
    artifact = ARTIFACTS[PretrainedModel(model), WeightFormat(format)]
    target = cache_directory(cache_dir) / artifact.filename
    if target.is_file():
        if _sha256(target) == artifact.sha256:
            return target
        log_warning("Cached artifact failed SHA-256 verification: %s", target)
    if _is_offline(offline):
        raise WeightDownloadError(f"No verified cached artifact at {target}; offline mode prevents downloading.")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries + 1):
        try:
            log_info("Downloading %s from %s", artifact.filename, RELEASE_TAG)
            _download_once(artifact, target, timeout)
            return target
        except (OSError, WeightDownloadError, HTTPException) as exc:
            permanent = isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code not in {408, 429}
            if permanent or attempt == retries:
                raise WeightDownloadError(f"Could not download {artifact.filename}: {exc}") from exc
            log_warning("Download failed; retrying %s: %s", artifact.filename, exc)
            time.sleep(min(2**attempt, 8))
    raise AssertionError("Unreachable download state")


def resolve_weights(
    source: str | Path,
    format: WeightFormat = WeightFormat.PT,
    *,
    cache_dir: str | Path | None = None,
    offline: bool | None = None,
) -> Path:
    """Resolve a local file or download a registered bare model identifier.

    Local files are never downloaded or treated as official release artifacts.
    Explicit Path objects always refer to local files.
    """
    path = Path(source).expanduser()
    if path.is_file():
        if path.suffix.lower() == ".onnx" and format == WeightFormat.PT:
            raise ValueError("ONNX files are not PyTorch checkpoints; use a .pt checkpoint instead.")
        return path
    model = pretrained_identifier(source)
    if model is not None:
        return download_weights(model, format, cache_dir=cache_dir, offline=offline)
    raise FileNotFoundError(f"Weight file not found: {path}. Supported model identifiers: yolo11n, yolo11s.")
