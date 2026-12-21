"""Command line interface; later tasks add commands."""

import typer

from futbol_eye import __version__

app = typer.Typer(help="FutbolEye: football broadcast clip analysis.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Keep Typer in multi-command mode so `version` stays an explicit subcommand."""


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)
