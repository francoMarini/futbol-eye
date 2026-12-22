import hashlib
import json
import os
import shutil
import stat
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner, Result

from futbol_eye import components
from futbol_eye.cli import app
from futbol_eye.demo import render
from futbol_eye.demo.manifest import Manifest, ManifestClip
from futbol_eye.io.video import InvalidVideoError
from futbol_eye.models.registry import WeightsDownloadError
from futbol_eye.pipeline import ClipResult

REVISIONS = {"detector": "coco:yolo26s.pt", "pitch": "disabled", "siglip": "repo@sha"}
FPS = 2.0
CLIP_S = 15
GREY_STEP = 8
SECONDS = {"one": 12.5, "two": 30.0}


def _entry(slug: str, **over: Any) -> dict[str, Any]:
    return {
        "slug": slug,
        "title": f"Title {slug}",
        "match": f"Match {slug}",
        "source_url": f"https://example.org/{slug}",
        "sha256": hashlib.sha256(slug.encode()).hexdigest(),
        "start_s": 3,
        "duration_s": CLIP_S,
        "license": "CC-BY-3.0",
        "attribution": "NK Nafta 1903",
        "license_url": "https://creativecommons.org/licenses/by/3.0/",
    } | over


class _Components:
    model_revisions = REVISIONS


class _Env:
    """A catalogue of two clips, their sources and recorders for the faked parts."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.out = tmp_path / "space"
        self.sources = tmp_path / "sources"
        self.sources.mkdir()
        self.catalog = tmp_path / "clips.yaml"
        self.write_catalog([_entry("one"), _entry("two")])
        for slug in SECONDS:
            (self.sources / f"{slug}.mp4").write_bytes(slug.encode())
        self.built = 0
        self.analyzed: list[tuple[Path, Path, Any]] = []
        self.ffmpeg_log = tmp_path / "ffmpeg.log"
        self.annotated = _video(tmp_path / "annotated.avi", CLIP_S)

    def write_catalog(self, entries: list[dict[str, Any]]) -> None:
        self.catalog.write_text(yaml.safe_dump(entries), encoding="utf-8")

    def invoke(self) -> Result:
        return CliRunner().invoke(
            app,
            ["render-demo", "--catalog", str(self.catalog), "--out", str(self.out),
             "--sources", str(self.sources)],
        )  # fmt: skip

    def ffmpeg_calls(self) -> list[list[str]]:
        if not self.ffmpeg_log.exists():
            return []
        blocks = self.ffmpeg_log.read_text().split("--end--\n")
        return [block.splitlines() for block in blocks if block]


def _video(path: Path, seconds: float) -> Path:
    """A video whose frames get brighter, by `GREY_STEP` levels each."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (32, 16))
    assert writer.isOpened()
    for index in range(round(seconds * FPS)):
        writer.write(np.full((16, 32, 3), index * GREY_STEP, dtype=np.uint8))
    writer.release()
    return path


def _fake_ffmpeg(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """An `ffmpeg` on PATH that logs its arguments and writes its output file."""
    bin_dir = env.root / "bin"
    bin_dir.mkdir(exist_ok=True)
    exe = bin_dir / "ffmpeg"
    exe.write_text(
        "#!/bin/sh\n"
        f'{{ printf "%s\\n" "$@"; echo --end--; }} >> "{env.ffmpeg_log}"\n'
        'for last; do :; done\necho made > "$last"\n'
    )
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/bin{os.pathsep}/usr/bin")


def _fake_pipeline(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    def build(_settings: Any) -> _Components:
        env.built += 1
        return _Components()

    def analyze(video: Path, out_dir: Path, comps: Any, _cfg: Any) -> ClipResult:
        env.analyzed.append((video, out_dir, comps))
        assert video.is_file()
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(env.annotated, out_dir / "annotated.mp4")
        (out_dir / "stats.json").write_text("{}")
        return ClipResult(
            annotated=out_dir / "annotated.mp4",
            radar=None,
            stats=out_dir / "stats.json",
            heatmap=None,
            processing_seconds=SECONDS[out_dir.name],
            reliable_homography_share=None,
        )

    monkeypatch.setattr(components, "build_components", build)
    monkeypatch.setattr(render, "analyze_clip", analyze)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Env:
    env = _Env(tmp_path)
    _fake_ffmpeg(env, monkeypatch)
    _fake_pipeline(env, monkeypatch)
    return env


def _manifest(env: _Env) -> Manifest:
    return Manifest.model_validate_json((env.out / "manifest.json").read_text())


def _manifest_clip(**over: Any) -> ManifestClip:
    fields: dict[str, Any] = {
        "slug": "one",
        "title": "Title one",
        "match": "Match one",
        "source_url": "https://example.org/one",
        "attribution": "NK Nafta 1903",
        "license": "CC-BY-3.0",
        "license_url": "https://creativecommons.org/licenses/by/3.0/",
        "video": "clips/one/annotated.mp4",
        "stats": "clips/one/stats.json",
        "poster": "clips/one/poster.jpg",
        "processing_seconds": 12.5,
    }
    return ManifestClip(**(fields | over))


def test_manifest_round_trip() -> None:
    manifest = Manifest(
        clips=[_manifest_clip()], generated_at=datetime.now(UTC), models=dict(REVISIONS)
    )
    assert Manifest.model_validate_json(manifest.model_dump_json()) == manifest


def test_manifest_rejects_a_naive_time() -> None:
    with pytest.raises(ValidationError, match="generated_at"):
        Manifest(clips=[], generated_at=datetime(2026, 12, 22), models={})


def test_render_writes_manifest_and_assets(env: _Env) -> None:
    result = env.invoke()

    assert result.exit_code == 0, result.output
    out = env.out.resolve()
    manifest = _manifest(env)
    assert [clip.slug for clip in manifest.clips] == ["one", "two"]
    assert manifest.clips[0] == _manifest_clip()
    assert manifest.clips[1].processing_seconds == 30.0
    for clip in manifest.clips:
        assert (out / clip.video).is_file()
        assert (out / clip.stats).is_file()
        assert (out / clip.poster).is_file()
    assert manifest.models == REVISIONS
    assert manifest.generated_at.utcoffset() == timedelta(0)
    assert (out / "demo.gif").is_file()
    assert "one: processing time: 12.5 s" in result.stdout
    assert "two: processing time: 30.0 s" in result.stdout
    assert str(out / "manifest.json") in result.stdout
    assert env.built == 1
    assert [out_dir for _, out_dir, _ in env.analyzed] == [
        out / "clips" / "one",
        out / "clips" / "two",
    ]
    assert [video for video, _, _ in env.analyzed] == [
        env.sources.resolve() / "one.mp4",
        env.sources.resolve() / "two.mp4",
    ]


def test_render_makes_the_gif_from_the_first_clip(env: _Env) -> None:
    assert env.invoke().exit_code == 0

    (gif,) = env.ffmpeg_calls()
    assert gif[gif.index("-t") + 1] == "5"
    assert gif.index("-t") < gif.index("-i")
    assert gif[gif.index("-i") + 1] == str(env.out.resolve() / "clips" / "one" / "annotated.mp4")
    graph = gif[gif.index("-filter_complex") + 1]
    for part in ("fps=10", "scale=480:-1", "palettegen", "paletteuse"):
        assert part in graph
    assert gif[gif.index("-loop") + 1] == "0"
    assert gif[-1] == str(env.out.resolve() / "demo.gif")


def test_poster_is_the_middle_frame_as_a_640_px_wide_jpeg(env: _Env) -> None:
    assert env.invoke().exit_code == 0

    path = env.out / "clips" / "one" / "poster.jpg"
    assert path.read_bytes().startswith(b"\xff\xd8\xff")
    poster = cv2.imread(str(path))
    assert poster is not None
    assert poster.shape == (320, 640, 3)
    middle = round(CLIP_S * FPS) // 2
    assert float(poster.mean()) == pytest.approx(middle * GREY_STEP, abs=GREY_STEP / 2 - 1)


def test_render_fails_when_the_annotated_video_cannot_be_read(env: _Env) -> None:
    env.annotated.write_bytes(b"not a video")

    result = env.invoke()

    assert result.exit_code == 2
    assert "clip one: cannot open video" in result.output
    assert not (env.out / "manifest.json").exists()


def test_render_fails_when_the_weights_cannot_be_downloaded(
    env: _Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(_settings: Any) -> None:
        raise WeightsDownloadError("cannot download user/repo@abc: ConnectError: no route to host")

    monkeypatch.setattr(components, "build_components", unreachable)

    result = env.invoke()

    assert result.exit_code == 2
    assert "error: cannot download user/repo@abc: ConnectError: no route to host" in result.output
    assert not env.out.exists()


def test_render_names_every_clip_that_is_missing_or_different(env: _Env) -> None:
    env.write_catalog([_entry(slug) for slug in ("one", "two", "three", "four")])
    (env.sources / "two.mp4").write_bytes(b"other")
    (env.sources / "four.mp4").mkdir()

    result = env.invoke()

    assert result.exit_code == 2
    assert (
        "no <slug>.mp4 for: three, four; sha256 differs from the catalogue: two\n" in result.output
    )
    assert env.built == 0
    assert env.ffmpeg_calls() == []
    assert not env.out.exists()


def test_render_fails_without_ffmpeg(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")

    result = env.invoke()

    assert result.exit_code == 2
    assert "ffmpeg was not found" in result.output
    assert env.built == 0


def test_render_leaves_no_manifest_when_a_clip_fails(
    env: _Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert env.invoke().exit_code == 0
    working = render.analyze_clip

    def analyze(video: Path, out_dir: Path, comps: Any, cfg: Any) -> ClipResult:
        if out_dir.name == "two":
            raise InvalidVideoError("no decodable frames")
        return working(video, out_dir, comps, cfg)

    monkeypatch.setattr(render, "analyze_clip", analyze)

    result = env.invoke()

    assert result.exit_code == 2
    assert "clip two: no decodable frames" in result.output
    # The manifest and the GIF of the earlier run would describe files that this run overwrote.
    assert not (env.out / "manifest.json").exists()
    assert not (env.out / "demo.gif").exists()


def test_render_leaves_no_manifest_when_the_gif_fails(env: _Env) -> None:
    assert env.invoke().exit_code == 0
    (env.root / "bin" / "ffmpeg").write_text("#!/bin/sh\necho 'bad input' >&2\nexit 1\n")

    result = env.invoke()

    assert result.exit_code == 2
    assert "demo GIF" in result.output
    assert "bad input" in result.output
    assert not (env.out / "manifest.json").exists()
    assert not (env.out / "demo.gif").exists()


@pytest.mark.parametrize("stage", ["sources", "models"])
def test_render_keeps_the_earlier_demo_when_it_fails_before_the_first_analysis(
    env: _Env, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    assert env.invoke().exit_code == 0
    earlier = (env.out / "manifest.json").read_bytes()
    if stage == "sources":
        (env.sources / "two.mp4").write_bytes(b"other")
    else:

        def fail(_settings: Any) -> None:
            raise ValueError("detector_revision is not pinned")

        monkeypatch.setattr(components, "build_components", fail)

    assert env.invoke().exit_code == 2

    assert (env.out / "manifest.json").read_bytes() == earlier
    assert (env.out / "demo.gif").is_file()


def test_render_keeps_other_files_and_lists_only_the_catalogue(env: _Env) -> None:
    assert env.invoke().exit_code == 0
    env.write_catalog([_entry("two")])

    assert env.invoke().exit_code == 0

    assert [clip.slug for clip in _manifest(env).clips] == ["two"]
    assert (env.out / "clips" / "one" / "annotated.mp4").is_file()


@pytest.mark.parametrize(
    ("text", "message"),
    [("[]\n", "catalogue is empty"), ("- slug: x\n", "cannot load"), ("a: [", "cannot load")],
)
def test_render_rejects_a_bad_catalogue(env: _Env, text: str, message: str) -> None:
    env.catalog.write_text(text, encoding="utf-8")

    result = env.invoke()

    assert result.exit_code == 2
    assert message in result.output
    assert env.built == 0


def test_render_rejects_an_out_that_is_a_file(env: _Env) -> None:
    env.out.write_text("x")

    result = env.invoke()

    assert result.exit_code == 2
    assert "--out" in result.output


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ModuleNotFoundError("No module named 'torch'"), "ml extra"),
        (ValueError("pitch_revision is not pinned"), "not pinned"),
    ],
)
def test_render_reports_model_errors(
    env: _Env, monkeypatch: pytest.MonkeyPatch, error: Exception, message: str
) -> None:
    def fail(_settings: Any) -> None:
        raise error

    monkeypatch.setattr(components, "build_components", fail)

    result = env.invoke()

    assert result.exit_code == 2
    assert message in result.output
    assert not env.out.exists()


# --- real ffmpeg -------------------------------------------------------------------------


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        if os.environ.get("FUTBOL_EYE_REQUIRE_FFMPEG") == "1":
            pytest.fail("FUTBOL_EYE_REQUIRE_FFMPEG=1 but ffmpeg/ffprobe is not on PATH")
        pytest.skip("ffmpeg/ffprobe not installed")


def _probe(path: Path) -> dict[str, Any]:
    done = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
         "stream=codec_type,codec_name,width,height,nb_read_frames:format=duration",
         "-of", "json", str(path)],
        capture_output=True,
        check=True,
    )  # fmt: skip
    data: dict[str, Any] = json.loads(done.stdout)
    return data


def test_render_makes_the_gif_with_real_ffmpeg(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    _require_ffmpeg()
    _fake_pipeline(env, monkeypatch)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
         "-i", f"testsrc=size=1280x720:rate=30:duration={CLIP_S}", str(env.annotated)],
        check=True,
    )  # fmt: skip

    result = env.invoke()

    assert result.exit_code == 0, result.output
    gif = _probe(env.out / "demo.gif")
    (stream,) = gif["streams"]
    assert (stream["codec_name"], stream["width"], stream["height"]) == ("gif", 480, 270)
    assert int(stream["nb_read_frames"]) == pytest.approx(50, abs=2)
    assert float(gif["format"]["duration"]) == pytest.approx(5, abs=0.3)
    assert b"NETSCAPE2.0" in (env.out / "demo.gif").read_bytes()  # loops
