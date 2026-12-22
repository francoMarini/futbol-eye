"""Render the public demo: check the segment of each catalogue clip, analyse it, index the results.

Everything is written under the output directory: `clips/<slug>/` with what `analyze` writes and a
`poster.jpg`, `demo.gif` from the first clip and, last, `manifest.json`.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

import cv2

from futbol_eye.config import PipelineConfig
from futbol_eye.demo.catalog import DemoClip
from futbol_eye.demo.manifest import Manifest, ManifestClip
from futbol_eye.io.video import InvalidVideoError, iter_frames, probe
from futbol_eye.pipeline import ClipResult, PipelineComponents, analyze_clip

MANIFEST_NAME = "manifest.json"
GIF_NAME = "demo.gif"
CLIPS_DIR = "clips"
POSTER_NAME = "poster.jpg"
POSTER_WIDTH = 640
POSTER_JPEG_QUALITY = 85
GIF_WIDTH = 480
GIF_SECONDS = 5  # the README shows the GIF, which must stay under 5 MB
GIF_FPS = 10
_STDERR_TAIL_CHARS = 2000


class DemoRenderError(RuntimeError):
    """The demo cannot be rendered; the message says why."""


def _run_ffmpeg(args: list[str], what: str) -> None:
    done = subprocess.run(
        args,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        text=True,
        errors="replace",
    )
    if done.returncode != 0:
        tail = done.stderr[-_STDERR_TAIL_CHARS:].strip()
        raise DemoRenderError(f"{what}: ffmpeg exited with code {done.returncode}: {tail}")


def _check_segments(clips: list[DemoClip], paths: dict[str, Path]) -> None:
    """Every segment must be there and be the file whose hash the catalogue pins."""
    missing = [clip.slug for clip in clips if not paths[clip.slug].is_file()]
    different = [
        clip.slug
        for clip in clips
        if clip.slug not in missing and _sha256(paths[clip.slug]) != clip.sha256
    ]
    problems = []
    if missing:
        problems.append(f"no <slug>.mp4 for: {', '.join(missing)}")
    if different:
        problems.append(f"sha256 differs from the catalogue: {', '.join(different)}")
    if problems:
        raise DemoRenderError("; ".join(problems))


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _make_gif(ffmpeg: str, video: Path, out: Path) -> None:
    graph = (
        f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos,split[frames][sample];"
        "[sample]palettegen[palette];[frames][palette]paletteuse"
    )
    _run_ffmpeg(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-t", str(GIF_SECONDS),
            "-i", str(video),
            "-filter_complex", graph,
            "-loop", "0",
            str(out),
        ],
        "demo GIF",
    )  # fmt: skip


def _write_poster(video: Path) -> None:
    """Save the middle frame of `video` as a JPEG next to it."""
    info = probe(video)
    frame = next(islice(iter_frames(video, info.height), info.n_frames // 2, None), None)
    if frame is None:
        raise InvalidVideoError(f"cannot read the middle frame of {video}")
    size = (POSTER_WIDTH, round(info.height * POSTER_WIDTH / info.width))
    poster = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    out = video.with_name(POSTER_NAME)
    if not cv2.imwrite(str(out), poster, [cv2.IMWRITE_JPEG_QUALITY, POSTER_JPEG_QUALITY]):
        raise DemoRenderError(f"cannot write {out}")


def _manifest_clip(clip: DemoClip, result: ClipResult, out: Path) -> ManifestClip:
    return ManifestClip(
        slug=clip.slug,
        title=clip.title,
        match=clip.match,
        source_url=clip.source_url,
        attribution=clip.attribution,
        license=clip.license,
        license_url=clip.license_url,
        video=result.annotated.relative_to(out).as_posix(),
        stats=result.stats.relative_to(out).as_posix(),
        poster=result.annotated.with_name(POSTER_NAME).relative_to(out).as_posix(),
        processing_seconds=result.processing_seconds,
    )


def render_demo(  # noqa: PLR0913, PLR0917 - the command's inputs and its two callbacks
    clips: list[DemoClip],
    sources: Path,
    out: Path,
    build: Callable[[], PipelineComponents],
    cfg: PipelineConfig,
    on_clip: Callable[[str, float], None],
) -> tuple[Path, Path]:
    """Render `clips` (not empty) into `out` and return the paths of the manifest and the GIF.

    `sources` holds the segment `<slug>.mp4` of each clip. All of them are checked before `build`
    loads the models, and `out` is not touched before that. `on_clip` receives each clip's slug and
    processing time.

    The components are built once: `analyze_clip` gets a new tracker for each clip, and the
    reducer is fitted anew. A manifest and a GIF left in `out` by an earlier run are removed
    before the first analysis, so there is a manifest only when everything succeeded.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise DemoRenderError("ffmpeg was not found on PATH; install ffmpeg to render the demo")
    paths = {clip.slug: sources / f"{clip.slug}.mp4" for clip in clips}
    _check_segments(clips, paths)

    components = build()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / MANIFEST_NAME
    gif = out / GIF_NAME
    for stale in (manifest_path, gif):
        stale.unlink(missing_ok=True)
    results: list[ClipResult] = []
    for clip in clips:
        try:
            result = analyze_clip(paths[clip.slug], out / CLIPS_DIR / clip.slug, components, cfg)
            _write_poster(result.annotated)
        except InvalidVideoError as exc:
            raise DemoRenderError(f"clip {clip.slug}: {exc}") from exc
        results.append(result)
        on_clip(clip.slug, result.processing_seconds)

    _make_gif(ffmpeg, results[0].annotated, gif)
    manifest = Manifest(
        clips=[
            _manifest_clip(clip, result, out) for clip, result in zip(clips, results, strict=True)
        ],
        generated_at=datetime.now(UTC),
        models=components.model_revisions,
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest_path, gif
