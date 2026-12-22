"""Render the public demo: cut each catalogue clip from its source, analyse it, index the results.

Everything is written under the output directory: `clips/<slug>/` with what `analyze` writes and a
`poster.jpg`, `demo.gif` from the first clip and, last, `manifest.json`.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

import cv2

from futbol_eye.config import Settings
from futbol_eye.demo.catalog import DemoClip
from futbol_eye.demo.manifest import Manifest, ManifestClip
from futbol_eye.io.frame_rate import check_constant_frame_rate
from futbol_eye.io.video import InvalidVideoError, iter_frames, probe
from futbol_eye.pipeline import ClipResult, PipelineComponents, analyze_clip

MANIFEST_NAME = "manifest.json"
GIF_NAME = "demo.gif"
CLIPS_DIR = "clips"
POSTER_NAME = "poster.jpg"
SOURCE_SUFFIX = ".webm"
# The segments the owner approved were cut at this size and quality.
CUT_HEIGHT = 720
CUT_PRESET = "veryfast"
CUT_CRF = 18
# How much shorter than asked a cut may be: a few frames are lost to seeking and rounding.
CUT_TOLERANCE_S = 0.2
POSTER_WIDTH = 640
POSTER_JPEG_QUALITY = 85
GIF_WIDTH = 480
GIF_SECONDS = 8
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


def _cut(ffmpeg: str, clip: DemoClip, source: Path, out: Path, settings: Settings) -> None:
    """Cut the clip's segment into `out` and check that all of it is there.

    ffmpeg succeeds with a short or empty output when the source ends before the segment does.
    The frame rate is checked too, as `analyze` does for its input.
    """
    what = f"clip {clip.slug}"
    _run_ffmpeg(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-ss", str(clip.start_s),
            "-i", str(source),
            "-t", str(clip.duration_s),
            "-an",
            "-vf", f"scale=-2:{CUT_HEIGHT}",
            "-c:v", "libx264",
            "-preset", CUT_PRESET,
            "-crf", str(CUT_CRF),
            str(out),
        ],
        what,
    )  # fmt: skip
    short = (
        f"{what}: the cut is shorter than the {clip.duration_s:g} s asked for from second "
        f"{clip.start_s:g}; is {source.name} a truncated download?"
    )
    try:
        info = probe(out)
        length_s = info.n_frames / info.fps
        if length_s < clip.duration_s - CUT_TOLERANCE_S:
            raise DemoRenderError(f"{short} (got {length_s:.2f} s)")
    except InvalidVideoError as exc:  # no frames at all
        raise DemoRenderError(f"{short} ({exc})") from exc
    try:
        check_constant_frame_rate(out, info.fps, settings.video)
    except InvalidVideoError as exc:
        raise DemoRenderError(f"{what}: {exc}") from exc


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
    settings: Settings,
    on_clip: Callable[[str, float], None],
) -> tuple[Path, Path]:
    """Render `clips` (not empty) into `out` and return the paths of the manifest and the GIF.

    `sources` holds `<slug>.webm` for each clip, which may be only the first part of the full
    video. Every source is checked and cut before `build` loads the models, and `out` is not
    touched before that. `on_clip` receives each clip's slug and processing time.

    The components are built once: `analyze_clip` gets a new tracker for each clip, and the
    reducer is fitted anew. A manifest and a GIF left in `out` by an earlier run are removed
    before the first analysis, so there is a manifest only when everything succeeded.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise DemoRenderError("ffmpeg was not found on PATH; install ffmpeg to render the demo")
    paths = {clip.slug: sources / f"{clip.slug}{SOURCE_SUFFIX}" for clip in clips}
    missing = [f"{slug} ({path})" for slug, path in paths.items() if not path.is_file()]
    if missing:
        raise DemoRenderError(f"source video missing for: {', '.join(missing)}")

    with tempfile.TemporaryDirectory() as tmp:
        cuts = {clip.slug: Path(tmp) / f"{clip.slug}.mp4" for clip in clips}
        for clip in clips:
            _cut(ffmpeg, clip, paths[clip.slug], cuts[clip.slug], settings)
        components = build()
        out.mkdir(parents=True, exist_ok=True)
        manifest_path = out / MANIFEST_NAME
        gif = out / GIF_NAME
        for stale in (manifest_path, gif):
            stale.unlink(missing_ok=True)
        results: list[ClipResult] = []
        for clip in clips:
            try:
                result = analyze_clip(
                    cuts[clip.slug], out / CLIPS_DIR / clip.slug, components, settings.pipeline
                )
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
