from typer.testing import CliRunner

from futbol_eye import __version__
from futbol_eye.cli import app


def test_version_command_prints_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__
