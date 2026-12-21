import json

import pytest

from futbol_eye.logging import configure_logging, get_logger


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
