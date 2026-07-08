"""Logging configuration for RAG Knowledge Graph Platform (GraphRAG)."""

from __future__ import annotations

import logging
import os


def configure_logging() -> None:
    """Configure root logging from the LOG_LEVEL environment variable."""
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)
