import json
import logging as stdlib_logging
from collections.abc import Iterator

import pytest

from futbol_eye.logging import configure_logging, get_logger


@pytest.fixture(autouse=True)
def _drop_stdlib_handler() -> Iterator[None]:
    """Do not leave our root handler bound to a closed capture stream."""
    yield
    root = stdlib_logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, "_futbol_eye_handler", False)]:
        root.removeHandler(handler)


def test_logging_emits_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True)
    get_logger("test").info("hello", answer=42)
    line = capsys.readouterr().out.strip().splitlines()[-1]
    data = json.loads(line)
    assert data["event"] == "hello"
    assert data["answer"] == 42
    assert data["level"] == "info"
    assert data["logger"] == "test"


def test_logging_console_mode(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=False)
    get_logger("test").info("hello")
    assert "hello" in capsys.readouterr().out


def test_logging_respects_level(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="WARNING", json=True)
    get_logger("test").info("quiet")
    assert capsys.readouterr().out == ""


def test_configure_logging_rejects_unknown_level() -> None:
    with pytest.raises(ValueError, match="Unknown log level"):
        configure_logging(level="LOUD")  # type: ignore[arg-type]


def test_stdlib_logger_emits_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True)
    stdlib_logging.getLogger("uvicorn.error").warning("started %s", "ok")
    line = capsys.readouterr().out.strip().splitlines()[-1]
    data = json.loads(line)
    assert data["event"] == "started ok"
    assert data["level"] == "warning"
    assert data["logger"] == "uvicorn.error"
    assert "timestamp" in data


def test_stdlib_exception_is_rendered_in_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True)
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        stdlib_logging.getLogger("rq.worker").exception("job crashed")
    data = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert "RuntimeError: boom" in data["exception"]


def test_stdlib_respects_level_and_reconfigure_does_not_duplicate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(level="WARNING", json=True)
    configure_logging(level="WARNING", json=True)
    log = stdlib_logging.getLogger("somelib.sub")
    log.info("quiet")
    log.error("loud")
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["event"] == "loud"
