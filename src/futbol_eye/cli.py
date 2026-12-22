"""Command line interface: version, analyze, the demo, service and training commands.

The demo commands are fetch-demo-sources and render-demo; the training commands are train,
evaluate and publish.
"""

import os
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer

from futbol_eye import __version__
from futbol_eye.config import PitchConfig, Settings
from futbol_eye.pitch.model import PitchModel
from futbol_eye.training.config import TrainConfig, load_train_config
from futbol_eye.training.metrics import (
    DetectionMetrics,
    EvalTask,
    PitchMetrics,
    read_metrics_json,
    write_metrics_json,
)
from futbol_eye.training.model_card import render_model_card

if TYPE_CHECKING:
    from futbol_eye.demo.catalog import DemoClip
    from futbol_eye.pipeline.types import PipelineComponents

app = typer.Typer(help="FutbolEye: football broadcast clip analysis.", no_args_is_help=True)

EXIT_MISSING_INPUT = 2
ROBOFLOW_KEY_ENV = "ROBOFLOW_API_KEY"
WANDB_KEY_ENV = "WANDB_API_KEY"
WANDB_MODE_ENV = "WANDB_MODE"
WANDB_DISABLED = "disabled"
HF_TOKEN_ENV = "HF_TOKEN"
METRICS_FILENAME = "metrics.json"
README_FILENAME = "README.md"
DATA_FILENAME = "data.yaml"
NOT_AVAILABLE = "n/a"
NOT_PUBLISHED = "Not published."
DEFAULT_API_HOST = "127.0.0.1"  # loopback: the API is for local or private use
DEFAULT_API_PORT = 8000
API_FACTORY = "futbol_eye.api.main:create_app_from_settings"
ML_EXTRA_HINT = "Install the ml extra: pip install 'futbol-eye[ml]'."


class TrainTask(StrEnum):
    detect = "detect"
    pitch = "pitch"


# CLI task name -> TrainConfig.task / EvalTask.
_CONFIG_TASK: dict[TrainTask, EvalTask] = {TrainTask.detect: "detect", TrainTask.pitch: "pose"}

ConfigOpt = Annotated[Path, typer.Option("--config", help="Training YAML file.")]
CatalogOpt = Annotated[Path, typer.Option("--catalog", help="Clip catalogue (YAML).")]
DEFAULT_CATALOG = Path("demo/clips.yaml")


def _fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(EXIT_MISSING_INPUT)


def _require_env(name: str, hint: str = "") -> str:
    value = os.environ.get(name)
    if not value:
        _fail(f"{name} is not set.{hint}")
    return value


def _fmt(value: float | None) -> str:
    return NOT_AVAILABLE if value is None else f"{value:.3f}"


def _summary(metrics: DetectionMetrics | PitchMetrics) -> str:
    if isinstance(metrics, DetectionMetrics):
        return (
            f"mAP50={_fmt(metrics.map50)} mAP50-95={_fmt(metrics.map50_95)} "
            f"ball_recall={_fmt(metrics.ball_recall)}"
        )
    return (
        f"pose mAP50={_fmt(metrics.pose_map50)} "
        f"reprojection_error_m={_fmt(metrics.mean_reprojection_error_m)} "
        f"frames_with_homography={_fmt(metrics.frames_with_homography)}"
    )


def _load_cfg(path: Path) -> TrainConfig:
    try:
        return load_train_config(path)
    except (OSError, ValueError) as exc:
        _fail(f"cannot load config {path}: {exc}")


@app.callback()
def main() -> None:
    """Keep Typer in multi-command mode so `version` stays an explicit subcommand."""


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def train(
    task: Annotated[TrainTask, typer.Argument(help="Which model to train: detect or pitch.")],
    config: ConfigOpt,
    runs_root: Annotated[
        Path, typer.Option("--runs-root", help="Where runs are stored (e.g. Drive).")
    ],
    data_root: Annotated[Path, typer.Option("--data-root", help="Dataset download root.")] = Path(
        "datasets"
    ),
) -> None:
    """Download the dataset, train (or resume) a model and print the path of best.pt."""
    cfg = _load_cfg(config)
    if cfg.task != _CONFIG_TASK[task]:
        _fail(f"task {task.value!r} does not match config task {cfg.task!r}.")
    # Absolute: Ultralytics puts a relative run folder under its own SETTINGS["runs_dir"].
    runs_root = runs_root.resolve()
    api_key = _require_env(ROBOFLOW_KEY_ENV)
    if os.environ.get(WANDB_MODE_ENV) != WANDB_DISABLED:
        _require_env(WANDB_KEY_ENV, f" Set {WANDB_MODE_ENV}={WANDB_DISABLED} to turn W&B off.")

    from futbol_eye.training.roboflow_adapter import download_dataset  # noqa: PLC0415 - lazy: train extra
    from futbol_eye.training.train import train as run_training  # noqa: PLC0415 - lazy: train extra

    spec = cfg.dataset
    # Deterministic path: a resumed run needs the dataset where the first run saw it.
    # Absolute: Ultralytics resolves a relative dataset path against its own datasets dir.
    target = (data_root / f"{spec.project}-v{spec.version}").resolve()
    dataset_dir = download_dataset(spec, target, api_key).resolve()
    if task is TrainTask.pitch:
        from futbol_eye.training.datasets import write_pose_data_yaml  # noqa: PLC0415 - lazy: train extra

        pitch_cfg = PitchConfig()
        data_yaml = write_pose_data_yaml(
            dataset_dir, PitchModel(pitch_cfg.length_m, pitch_cfg.width_m)
        )
    else:
        data_yaml = dataset_dir / DATA_FILENAME
        if not data_yaml.is_file():
            _fail(f"{data_yaml} not found after the dataset download.")
    typer.echo(f"data yaml: {data_yaml}")
    typer.echo(str(run_training(cfg, data_yaml, runs_root)))


@app.command()
def evaluate(
    config: ConfigOpt,
    weights: Annotated[Path, typer.Option("--weights", help="Trained weights (best.pt).")],
    out: Annotated[Path, typer.Option("--out", help="Where to write the metrics JSON.")],
    data_yaml: Annotated[Path, typer.Option("--data-yaml", help="Dataset data file.")],
) -> None:
    """Evaluate weights on the test split and write the metrics JSON.

    The adapter also writes metrics.json next to the weights.
    """
    cfg = _load_cfg(config)
    data_yaml = data_yaml.resolve()  # Ultralytics resolves relative paths its own way
    if not data_yaml.is_file():
        _fail(f"data yaml not found: {data_yaml}")

    from futbol_eye.training.evaluate import evaluate as run_evaluation  # noqa: PLC0415 - lazy: train extra

    metrics = run_evaluation(weights, data_yaml, cfg.task)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_metrics_json(metrics, out)
    typer.echo(f"{_summary(metrics)} -> {out}")


@app.command()
def publish(  # noqa: PLR0913, PLR0917 - one CLI option per parameter
    config: ConfigOpt,
    folder: Annotated[Path, typer.Option("--folder", help="Folder with weights and metrics.")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip the confirmation prompt.")] = False,
    metrics: Annotated[
        Path | None, typer.Option("--metrics", help="Default: FOLDER/metrics.json.")
    ] = None,
    wandb_url: Annotated[
        str, typer.Option("--wandb-url", help="W&B run URL for the model card.")
    ] = "",
    repo_id: Annotated[
        str | None, typer.Option("--repo-id", help="Hub repo ID. Default: hf_repo of the config.")
    ] = None,
) -> None:
    """Write the model card and upload the folder to the Hugging Face Hub after confirmation."""
    cfg = _load_cfg(config)
    if not folder.is_dir():
        _fail(f"folder to publish not found: {folder}")
    _require_env(HF_TOKEN_ENV)
    metrics_path = metrics or folder / METRICS_FILENAME
    try:
        values = read_metrics_json(metrics_path, cfg.task)
        card = render_model_card(cfg, values, wandb_url)
    except (OSError, ValueError) as exc:
        _fail(f"cannot build the model card from {metrics_path}: {exc}")

    from futbol_eye.training.hub_adapter import HfHubClient  # noqa: PLC0415 - lazy: train extra
    from futbol_eye.training.publish import publish as run_publish  # noqa: PLC0415 - lazy: train extra

    readme = folder / README_FILENAME

    def confirm_and_write(prompt: str) -> bool:
        note = f"{prompt} {readme} will be written (overwritten if present)."
        if not (yes or typer.confirm(note)):
            return False
        readme.write_text(card, encoding="utf-8")
        return True

    sha = run_publish(folder, repo_id or cfg.hf_repo, HfHubClient(), confirm_and_write)
    typer.echo(NOT_PUBLISHED if sha is None else f"Published: {sha}")


def _build_components(settings: Settings) -> "PipelineComponents":
    from futbol_eye import components  # noqa: PLC0415 - lazy: ml extra

    try:
        return components.build_components(settings)
    except ModuleNotFoundError as exc:
        _fail(f"{exc}. {ML_EXTRA_HINT}")
    except ValueError as exc:  # model resolution or an incompatible model file
        _fail(str(exc))


@app.command()
def analyze(
    video: Annotated[Path, typer.Argument(help="Broadcast clip to analyse.")],
    out: Annotated[Path, typer.Option("--out", help="Folder for the output artifacts.")],
) -> None:
    """Analyse a clip and print the paths of the generated artifacts.

    The radar and the heatmap are written only when the pitch model is enabled
    (FUTBOL_EYE_MODELS__PITCH_ENABLED). Otherwise, a radar.json or heatmap.png left in the output
    folder by an earlier run is removed.

    The input checks (video readable, constant frame rate, `--out` usable) run before any model is
    downloaded.
    """
    video = video.resolve()
    if not video.is_file():
        _fail(f"video not found: {video}")
    out = out.resolve()
    if out.exists() and not out.is_dir():
        _fail(f"--out exists and is not a directory: {out}")

    from futbol_eye import pipeline  # noqa: PLC0415 - lazy: ml extra
    from futbol_eye.config import load_settings  # noqa: PLC0415 - lazy: reads the environment
    from futbol_eye.io.frame_rate import (  # noqa: PLC0415 - lazy: video backend
        FfprobeMissingError,
        check_constant_frame_rate,
    )
    from futbol_eye.io.video import InvalidVideoError, probe  # noqa: PLC0415 - lazy: video backend

    settings = load_settings()
    try:
        check_constant_frame_rate(video, probe(video).fps, settings.video)
    except (InvalidVideoError, FfprobeMissingError) as exc:
        _fail(str(exc))
    built = _build_components(settings)
    out.mkdir(parents=True, exist_ok=True)
    try:
        result = pipeline.analyze_clip(video, out, built, settings.pipeline)
    except InvalidVideoError as exc:
        _fail(str(exc))
    for path in (result.annotated, result.radar, result.stats, result.heatmap):
        if path is not None:
            typer.echo(str(path))
    typer.echo(f"processing time: {result.processing_seconds:.1f} s")
    if result.reliable_homography_share is not None:
        typer.echo(f"reliable homography: {result.reliable_homography_share:.0%}")


def _load_catalog(path: Path) -> "list[DemoClip]":
    import yaml  # noqa: PLC0415 - lazy: demo only

    from futbol_eye.demo.catalog import load_catalog  # noqa: PLC0415 - lazy: demo only

    try:
        return load_catalog(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        _fail(f"cannot load the catalogue {path}: {exc}")


@app.command()
def fetch_demo_sources(
    out: Annotated[Path, typer.Option("--out", help="Folder for one <slug>.webm per clip.")],
    catalog: CatalogOpt = DEFAULT_CATALOG,
) -> None:
    """Download the sources that render-demo cuts the clips from.

    Only the first part of each video is fetched, up to a margin after the clip, in ranges with a
    pause between requests. The first refusal of the server stops the command.
    """
    clips = _load_catalog(catalog)
    try:
        from futbol_eye.demo.sources import (  # noqa: PLC0415 - lazy: ml extra
            SourceFetchError,
            fetch_sources,
        )
    except ModuleNotFoundError as exc:
        _fail(f"{exc}. {ML_EXTRA_HINT}")

    def report(slug: str, written: int, size: int) -> None:
        typer.echo(f"{slug}: {written} of {size} bytes")

    try:
        fetch_sources(clips, out.resolve(), report)
    except (SourceFetchError, OSError) as exc:
        _fail(str(exc))


@app.command()
def render_demo(
    out: Annotated[Path, typer.Option("--out", help="Folder of the static demo.")],
    sources: Annotated[
        Path, typer.Option("--sources", help="Folder with one <slug>.webm per clip.")
    ],
    catalog: CatalogOpt = DEFAULT_CATALOG,
) -> None:
    """Cut and analyse every clip of the catalogue, then write manifest.json and demo.gif.

    Every source must be present; all clips are cut and checked before any model is loaded. The
    manifest is written last, so it exists only when every clip succeeded.
    """
    out = out.resolve()
    if out.exists() and not out.is_dir():
        _fail(f"--out exists and is not a directory: {out}")

    from futbol_eye.demo.render import DemoRenderError  # noqa: PLC0415 - lazy: video backend
    from futbol_eye.demo.render import render_demo as render  # noqa: PLC0415 - lazy: video backend
    from futbol_eye.io.frame_rate import FfprobeMissingError  # noqa: PLC0415 - lazy: video backend

    clips = _load_catalog(catalog)
    settings = _service_settings()

    def report(slug: str, seconds: float) -> None:
        typer.echo(f"{slug}: processing time: {seconds:.1f} s")

    try:
        written = render(
            clips,
            sources.resolve(),
            out,
            lambda: _build_components(settings),
            settings,
            report,
        )
    except (DemoRenderError, FfprobeMissingError) as exc:
        _fail(str(exc))
    for path in written:
        typer.echo(str(path))


def _service_settings() -> Settings:
    """Load the settings; a bad FUTBOL_EYE_* value exits 2."""
    from pydantic import ValidationError  # noqa: PLC0415 - lazy: service only

    from futbol_eye.config import load_settings  # noqa: PLC0415 - lazy: reads the environment

    try:
        return load_settings()
    except (ValidationError, OSError) as exc:
        _fail(f"invalid configuration: {exc}")


@app.command()
def api(
    host: Annotated[str, typer.Option("--host", help="Interface to bind.")] = DEFAULT_API_HOST,
    port: Annotated[int, typer.Option("--port", help="Port to listen on.")] = DEFAULT_API_PORT,
) -> None:
    """Serve the HTTP API with uvicorn."""
    import uvicorn  # noqa: PLC0415 - lazy: service only

    from futbol_eye.logging import configure_logging  # noqa: PLC0415 - lazy: service only

    configure_logging(_service_settings().log_level)
    # log_config=None: keep our structlog handlers instead of uvicorn's own configuration.
    uvicorn.run(API_FACTORY, factory=True, host=host, port=port, log_config=None)


@app.command()
def worker() -> None:
    """Run an RQ worker: purge expired jobs, download the weights, then process the queue."""
    import time  # noqa: PLC0415 - lazy: service only

    import rq  # noqa: PLC0415 - lazy: service only
    from redis import Redis  # noqa: PLC0415 - lazy: service only

    from futbol_eye import components  # noqa: PLC0415 - lazy: service only
    from futbol_eye.api.purge import purge_once  # noqa: PLC0415 - lazy: service only
    from futbol_eye.logging import configure_logging  # noqa: PLC0415 - lazy: service only
    from futbol_eye.models.registry import WeightsDownloadError  # noqa: PLC0415 - lazy: service only
    from futbol_eye.worker.rq_worker import JobWorker  # noqa: PLC0415 - lazy: service only
    from futbol_eye.worker.store import LocalArtifactStore  # noqa: PLC0415 - lazy: service only

    settings = _service_settings()
    configure_logging(settings.log_level)
    purge_once(LocalArtifactStore(settings.storage.root), settings.queue.job_ttl_s, time.time())
    try:
        components.download_weights(settings)
    except ModuleNotFoundError as exc:
        _fail(f"{exc}. {ML_EXTRA_HINT}")
    except (ValueError, WeightsDownloadError) as exc:  # model resolution; Hub or network
        _fail(str(exc))
    connection = Redis.from_url(settings.queue.redis_url)
    queue = rq.Queue(settings.queue.queue_name, connection=connection)
    # rq sets its own loggers to INFO at import; pass the level so settings win.
    JobWorker([queue], connection=connection).work(logging_level=settings.log_level)
