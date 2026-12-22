"""Build the model-backed pipeline components from the settings.

The adapter modules import heavy libraries (``ml`` extra) at module top, so they are imported
inside `build_components` only: importing this module needs core dependencies alone.
"""

from __future__ import annotations

from futbol_eye.config import ModelsConfig, Settings
from futbol_eye.models.registry import ResolvedModels, resolve_models
from futbol_eye.pipeline.types import PipelineComponents, pitch_model
from futbol_eye.pitch.protocols import KeypointDetector, NullKeypointDetector
from futbol_eye.tracking.protocols import Tracker

_UNPINNED = "unpinned"
_NO_PITCH_MODEL = "none (degraded mode)"


def _revisions(cfg: ModelsConfig, resolved: ResolvedModels) -> dict[str, str]:
    """Human-readable weight identifiers for `stats.json`."""
    if resolved.detector_source == "coco":
        detector = f"coco:{cfg.coco_detector_file}"
    else:
        detector = f"{cfg.detector_repo}@{cfg.detector_revision}"
    pitch = _NO_PITCH_MODEL if resolved.pitch is None else f"{cfg.pitch_repo}@{cfg.pitch_revision}"
    siglip = f"{cfg.siglip_repo}@{cfg.siglip_revision or _UNPINNED}"
    return {"detector": detector, "pitch": pitch, "siglip": siglip}


def limit_torch_threads() -> None:
    """Make torch single-threaded in this process. For a parent that forks after loading models.

    Torch's Linux wheels use GNU OpenMP. Once a process has run a parallel region (loading
    weights is enough), its thread pool does not survive a fork: the first parallel region in
    the child waits forever for threads that do not exist there. With one thread, torch starts no
    parallel region. A forked child is not stuck on one thread: Ultralytics sets the count from
    the CPUs at its first predict. See ADR 0004.
    """
    import torch  # noqa: PLC0415

    torch.set_num_threads(1)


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
