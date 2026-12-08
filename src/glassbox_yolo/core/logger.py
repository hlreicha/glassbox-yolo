"""Package logging; applications control handlers and levels."""

import logging
from typing import Any

_LOGGER = logging.getLogger("glassbox_yolo")
_LOGGER.addHandler(logging.NullHandler())


def get_logger() -> logging.Logger:
    """Return the package logger."""
    return _LOGGER


def configure_logging(level: int = logging.INFO) -> None:
    """Configure logging for standalone CLI use, without replacing host handlers."""
    logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")


def log_info(message: str, *args: Any) -> None:
    """Log an informational message using lazy percent formatting."""
    _LOGGER.info(message, *args)


def log_warning(message: str, *args: Any) -> None:
    """Log a warning."""
    _LOGGER.warning(message, *args)


def log_error(message: str, *args: Any) -> None:
    """Log an error."""
    _LOGGER.error(message, *args)
