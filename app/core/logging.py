"""Application logging configuration."""

import logging
import sys


def setup_logging(app_env: str = "development") -> None:
    """Configure root logger with structured format."""
    normalized_env = app_env.strip().lower()
    level = logging.DEBUG if normalized_env == "development" else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
