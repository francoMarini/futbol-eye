"""Structured logging built on structlog."""

import logging as stdlib_logging
import sys
from typing import Literal, get_args

import structlog

_HANDLER_FLAG = "_futbol_eye_handler"
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def configure_logging(level: LogLevel = "INFO", json: bool = True) -> None:
    """Configure structlog to write JSON (or console) lines to stdout."""
    numeric = stdlib_logging.getLevelNamesMapping().get(level)
    if level not in get_args(LogLevel) or numeric is None:
        raise ValueError(f"Unknown log level {level!r}; expected one of {get_args(LogLevel)}")
    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer(colors=False)
    )
    shared: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.format_exc_info,
    ]
    structlog.configure(
        processors=[*shared, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(numeric),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=False,
    )
    _configure_stdlib(numeric, shared, renderer)


def _configure_stdlib(
    numeric: int,
    shared: list[structlog.typing.Processor],
    renderer: structlog.typing.Processor,
) -> None:
    """Render stdlib records (uvicorn, rq, libraries) through the same processors."""
    handler = stdlib_logging.StreamHandler(sys.stdout)
    setattr(handler, _HANDLER_FLAG, True)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=[structlog.stdlib.add_logger_name, *shared],
            processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, renderer],
        )
    )
    root = stdlib_logging.getLogger()
    for existing in [h for h in root.handlers if getattr(h, _HANDLER_FLAG, False)]:
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(numeric)


def get_logger(name: str) -> structlog.typing.FilteringBoundLogger:
    """Return a logger bound with the given name under the `logger` key."""
    return structlog.get_logger().bind(logger=name)  # type: ignore[no-any-return]
