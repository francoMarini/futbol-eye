"""Build the model-backed pipeline components from the settings.

The adapter modules import heavy libraries (``ml`` extra) at module top, so they are imported
inside the functions only: importing this module needs core dependencies alone.
"""

from __future__ import annotations

from importlib.util import find_spec

from futbol_eye.config import ModelsConfig, Settings
from futbol_eye.models.registry import ResolvedModels, resolve_models
from futbol_eye.pipeline.types import PipelineComponents, pitch_model
from futbol_eye.pitch.protocols import KeypointDetector, NullKeypointDetector
from futbol_eye.tracking.protocols import Tracker

_UNPINNED = "unpinned"
_NO_PITCH_MODEL = "none (degraded mode)"
# The modules of the `ml` extra that the adapters import.
_ML_MODULES = ("huggingface_hub", "torch", "trackers", "transformers", "ultralytics", "umap")
# What `SiglipEmbedder` loads: the repo also holds a tokenizer, which it does not use.
_SIGLIP_FILES = (
    "config.json",
    "preprocessor_config.json",
    "*.safetensors",
    "*.safetensors.index.json",
)


def _revisions(cfg: ModelsConfig, resolved: ResolvedModels) -> dict[str, str]:
    """Human-readable weight identifiers for `stats.json`."""
    if resolved.detector_source == "coco":
        detector = f"coco:{cfg.coco_detector_file}"
    else:
        detector = f"{cfg.detector_repo}@{cfg.detector_revision}"
    pitch = _NO_PITCH_MODEL if resolved.pitch is None else f"{cfg.pitch_repo}@{cfg.pitch_revision}"
    siglip = f"{cfg.siglip_repo}@{cfg.siglip_revision or _UNPINNED}"
    return {"detector": detector, "pitch": pitch, "siglip": siglip}


def download_weights(settings: Settings) -> None:
    """Fetch the pinned weights into the cache, without loading any model.

    For the worker, whose jobs load the models in their own process: a missing `ml` extra or a
    bad revision fails here, at start-up, and no job waits for a download. The COCO fallback
    detector is the exception: Ultralytics fetches that small file when it first loads it.
    """
    for module in _ML_MODULES:
        if find_spec(module) is None:
            raise ModuleNotFoundError(f"No module named {module!r}", name=module)
    from futbol_eye.models.hf_download import hub_download, hub_snapshot  # noqa: PLC0415

    models = settings.models
    resolve_models(models, hub_download)
    hub_snapshot(models.siglip_repo, models.siglip_revision, _SIGLIP_FILES, models.cache_dir)


def build_components(settings: Settings) -> PipelineComponents:
    """Resolve the pinned weights and load every adapter (needs the ``ml`` extra)."""
    from futbol_eye.detection.ultralytics_detector import UltralyticsDetector  # noqa: PLC0415
    from futbol_eye.models.hf_download import hub_download  # noqa: PLC0415
    from futbol_eye.pitch.ultralytics_keypoints import UltralyticsKeypointDetector  # noqa: PLC0415
    from futbol_eye.teams.siglip import SiglipEmbedder  # noqa: PLC0415
    from futbol_eye.teams.umap_reducer import UmapReducer  # noqa: PLC0415
    from futbol_eye.tracking.bytetrack import ByteTrackAdapter  # noqa: PLC0415

    models = settings.models
    pipeline = settings.pipeline
    resolved = resolve_models(models, hub_download)
    keypoints: KeypointDetector = (
        NullKeypointDetector()
        if resolved.pitch is None
        else UltralyticsKeypointDetector(
            resolved.pitch,
            pipeline.pitch.keypoint_imgsz,
            pipeline.pitch.keypoint_conf,
            pipeline.pitch.keypoint_box_conf,
        )
    )

    def tracker_factory(fps: float) -> Tracker:
        return ByteTrackAdapter(pipeline.tracking, fps)

    return PipelineComponents(
        detector=UltralyticsDetector(
            resolved.detector,
            pipeline.detection.imgsz,
            pipeline.detection.conf,
            resolved.detector_source,
        ),
        tracker_factory=tracker_factory,
        keypoints=keypoints,
        embedder=SiglipEmbedder(
            models.siglip_repo,
            models.siglip_revision,
            models.cache_dir,
            pipeline.teams.embed_batch_size,
        ),
        reducer=UmapReducer(pipeline.teams.umap_n_components, pipeline.teams.seed),
        pitch=pitch_model(pipeline.pitch),
        model_revisions=_revisions(models, resolved),
    )
