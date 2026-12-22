"""Render the Hugging Face model card from the training config and test metrics."""

from importlib import resources
from string import Template

from futbol_eye.training.config import TrainConfig
from futbol_eye.training.metrics import DetectionMetrics, PitchMetrics

TEMPLATE_PACKAGE = "futbol_eye.training.templates"
TEMPLATE_NAME = "model_card.md"
NOT_MEASURABLE = "n/a (not measurable)"
NOT_AVAILABLE = "n/a"
PERCENT_SCALE = 100
BASE_TAGS = ("football", "soccer", "yolo26")
TASK_TAGS = {"detect": "object-detection", "pose": "keypoint-detection"}
PROJECT_URL = "https://github.com/francoMarini/futbol-eye"
TITLES = {"detect": "FutbolEye detector", "pose": "FutbolEye pitch keypoints"}
SUMMARIES = {
    "detect": "YOLO26 detector for players, goalkeepers, referees and the ball in broadcast "
    "football footage.",
    "pose": "YOLO26 pose model that finds the 32 pitch keypoints used to fit a homography to the "
    "105 x 68 m pitch.",
}
INTENDED_USES = {
    "detect": "detects players, goalkeepers, referees and the ball",
    "pose": "finds pitch keypoints",
}


def load_template() -> str:
    return resources.files(TEMPLATE_PACKAGE).joinpath(TEMPLATE_NAME).read_text(encoding="utf-8")


def format_percent(value: float | None) -> str:
    """A 0..1 ratio as a percentage; ``None`` is never rendered as zero."""
    if value is None:
        return NOT_MEASURABLE
    return f"{value * PERCENT_SCALE:.1f} %"


def format_metres(value: float | None) -> str:
    if value is None:
        return NOT_MEASURABLE
    return f"{value:.2f} m"


def _detection_section(metrics: DetectionMetrics) -> str:
    lines = [
        f"- mAP50: {format_percent(metrics.map50)}",
        f"- mAP50-95: {format_percent(metrics.map50_95)}",
        f"- Ball recall: {format_percent(metrics.ball_recall)}",
        "",
        "| Class | mAP50 | mAP50-95 | Precision | Recall |",
        "|---|---|---|---|---|",
    ]
    for name, m in sorted(metrics.per_class.items()):
        lines.append(
            f"| {name} | {format_percent(m.map50)} | {format_percent(m.map50_95)} "
            f"| {format_percent(m.precision)} | {format_percent(m.recall)} |"
        )
    return "\n".join(lines)


def _pitch_section(metrics: PitchMetrics) -> str:
    lines = [
        f"- Pose mAP50: {format_percent(metrics.pose_map50)}",
        f"- Pose mAP50-95: {format_percent(metrics.pose_map50_95)}",
        f"- Mean reprojection error: {format_metres(metrics.mean_reprojection_error_m)}",
        f"- Frames with a reliable homography: {format_percent(metrics.frames_with_homography)}",
    ]
    if metrics.per_keypoint_error_m is not None:
        lines += ["", "| Keypoint | Mean error |", "|---|---|"]
        for index, error in enumerate(metrics.per_keypoint_error_m):
            shown = NOT_AVAILABLE if error is None else format_metres(error)
            lines.append(f"| {index} | {shown} |")
    return "\n".join(lines)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _training_run(wandb_url: str) -> str:
    """The link to the W&B run; empty without one, so the card does not mention W&B."""
    if not wandb_url:
        return ""
    return (
        f"\n- Training run: {wandb_url}\n\n"
        "W&B logs scalar metrics only; no dataset images are uploaded."
    )


def render_model_card(
    cfg: TrainConfig, metrics: DetectionMetrics | PitchMetrics, wandb_url: str
) -> str:
    """Fill the packaged template. Raises ``ValueError`` if metrics do not match the task."""
    if cfg.task == "detect" and isinstance(metrics, DetectionMetrics):
        section = _detection_section(metrics)
    elif cfg.task == "pose" and isinstance(metrics, PitchMetrics):
        section = _pitch_section(metrics)
    else:
        raise ValueError(f"metrics type {type(metrics).__name__} does not match task {cfg.task!r}")
    ds = cfg.dataset
    return Template(load_template()).substitute(
        pipeline_tag=TASK_TAGS[cfg.task],
        tags=_bullets([*BASE_TAGS, TASK_TAGS[cfg.task]]),
        datasets=_bullets([f"{ds.workspace}/{ds.project}"]),
        project_url=PROJECT_URL,
        title=TITLES[cfg.task],
        summary=SUMMARIES[cfg.task],
        intended_use=INTENDED_USES[cfg.task],
        base_model=cfg.base_model,
        imgsz=cfg.imgsz,
        epochs=cfg.epochs,
        patience=cfg.patience,
        batch=cfg.batch,
        seed=cfg.seed,
        fliplr=cfg.fliplr,
        training_run=_training_run(wandb_url),
        metrics_section=section,
        dataset_id=f"{ds.workspace}/{ds.project}",
        dataset_version=ds.version,
        dataset_format=ds.format,
    )
