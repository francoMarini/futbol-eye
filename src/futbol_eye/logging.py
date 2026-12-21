"""Structured logging built on structlog."""

import logging as stdlib_logging
import sys
from typing import Literal, get_args

import structlog

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def configure_logging(level: LogLevel = "INFO", json: bool = True) -> None:
    """Configure structlog to write JSON (or console) lines to stdout."""
    numeric = stdlib_logging.getLevelNamesMapping().get(level)
    if level not in get_args(LogLevel) or numeric is None:
        raise ValueError(f"Unknown log level {level!r}; expected one of {get_args(LogLevel)}")
    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> structlog.typing.FilteringBoundLogger:
    """Return a logger bound with the given name under the `logger` key."""
    return structlog.get_logger().bind(logger=name)  # type: ignore[no-any-return]
