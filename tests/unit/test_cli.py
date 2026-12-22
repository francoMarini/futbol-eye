import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import uvicorn
import yaml
from fakeredis import FakeRedis
from typer.testing import CliRunner

from futbol_eye import __version__, components
from futbol_eye.cli import app
from futbol_eye.config import Settings, StorageConfig
from futbol_eye.domain.types import VideoInfo
from futbol_eye.io.frame_rate import FfprobeMissingError, VariableFrameRateError
from futbol_eye.io.video import InvalidVideoError
from futbol_eye.models.registry import WeightsDownloadError
from futbol_eye.pipeline import ClipResult
from futbol_eye.training.metrics import (
    ClassMetrics,
    DetectionMetrics,
    PitchMetrics,
    build_detection_metrics,
    write_metrics_json,
)
from futbol_eye.worker import rq_worker, store


def test_version_command_prints_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


# --- train / evaluate / publish -------------------------------------------------------


DETECT_CFG = {
    "task": "detect",
    "base_model": "yolo26s.pt",
    "dataset": {"workspace": "ws", "project": "proj", "version": 3},
    "imgsz": 1280,
    "epochs": 1,
    "batch": 2,
    "patience": 1,
    "seed": 0,
    "fliplr": 0.5,
    "wandb_project": "wp",
    "run_name": "run1",
    "hf_repo": "user/repo",
}


def _write_cfg(tmp_path: Path, **over: Any) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({**DETECT_CFG, **over}), encoding="utf-8")
    return path


def _fake_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any) -> ModuleType:
    mod = ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _detection() -> DetectionMetrics:
    cm = ClassMetrics(map50=0.5, map50_95=0.3, precision=0.6, recall=0.7)
    return build_detection_metrics(0.5, 0.3, {"ball": cm})


class _Calls:
    def __init__(self) -> None:
        self.download: list[Any] = []
        self.train: list[Any] = []
        self.pose_yaml: list[Any] = []


def _patch_train(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Calls:
    calls = _Calls()

    def download(spec: Any, dest: Path, api_key: str) -> Path:
        calls.download.append((spec, dest, api_key))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "data.yaml").write_text("names: [ball]\n")
        return dest

    def train(cfg: Any, data_yaml: Path, runs_root: Path) -> Path:
        calls.train.append((cfg, data_yaml, runs_root))
        return runs_root / "best.pt"

    def pose_yaml(dataset_dir: Path, pitch: Any) -> Path:
        calls.pose_yaml.append(dataset_dir)
        return dataset_dir / "pose.yaml"

    _fake_module(monkeypatch, "futbol_eye.training.roboflow_adapter", download_dataset=download)
    _fake_module(monkeypatch, "futbol_eye.training.train", train=train)
    monkeypatch.setattr("futbol_eye.training.datasets.write_pose_data_yaml", pose_yaml)
    return calls


def test_help_lists_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in ("version", "train", "evaluate", "publish"):
        assert name in result.stdout


def test_train_dispatches_task(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _patch_train(monkeypatch, tmp_path)
    monkeypatch.setenv("ROBOFLOW_API_KEY", "rf")
    monkeypatch.setenv("WANDB_API_KEY", "wb")
    result = CliRunner().invoke(
        app,
        [
            "train", "detect", "--config", str(_write_cfg(tmp_path)),
            "--runs-root", str(tmp_path / "runs"), "--data-root", str(tmp_path / "data"),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert len(calls.train) == 1
    assert calls.download[0][1] == tmp_path / "data" / "proj-v3"
    assert calls.download[0][2] == "rf"
    assert calls.pose_yaml == []
    assert str(tmp_path / "runs" / "best.pt") in result.stdout


def test_train_pitch_writes_pose_yaml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _patch_train(monkeypatch, tmp_path)
    monkeypatch.setenv("ROBOFLOW_API_KEY", "rf")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    cfg = _write_cfg(tmp_path, task="pose")
    result = CliRunner().invoke(
        app,
        ["train", "pitch", "--config", str(cfg), "--runs-root", str(tmp_path / "r"),
         "--data-root", str(tmp_path / "d")],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert len(calls.pose_yaml) == 1
    assert calls.train[0][1].name == "pose.yaml"


def test_train_task_config_mismatch_exits_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _patch_train(monkeypatch, tmp_path)
    monkeypatch.setenv("ROBOFLOW_API_KEY", "rf")
    monkeypatch.setenv("WANDB_API_KEY", "wb")
    result = CliRunner().invoke(
        app, ["train", "pitch", "--config", str(_write_cfg(tmp_path)), "--runs-root", "r"]
    )
    assert result.exit_code == 2
    assert "does not match" in result.output
    assert calls.train == []


def test_missing_roboflow_key_exits_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _patch_train(monkeypatch, tmp_path)
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    monkeypatch.setenv("WANDB_API_KEY", "wb")
    result = CliRunner().invoke(
        app, ["train", "detect", "--config", str(_write_cfg(tmp_path)), "--runs-root", "r"]
    )
    assert result.exit_code == 2
    assert "ROBOFLOW_API_KEY" in result.output
    assert calls.download == []


def test_missing_wandb_key_exits_2_unless_disabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _patch_train(monkeypatch, tmp_path)
    monkeypatch.setenv("ROBOFLOW_API_KEY", "rf")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    args = ["train", "detect", "--config", str(_write_cfg(tmp_path)), "--runs-root", "r",
            "--data-root", str(tmp_path / "d")]  # fmt: skip
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "WANDB_MODE=disabled" in result.output
    assert calls.train == []
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert CliRunner().invoke(app, args).exit_code == 0


def test_evaluate_writes_metrics(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[Any] = []

    def fake_eval(weights: Path, data_yaml: Path, task: str) -> DetectionMetrics:
        seen.append((weights, data_yaml, task))
        return _detection()

    _fake_module(monkeypatch, "futbol_eye.training.evaluate", evaluate=fake_eval)
    (tmp_path / "d.yaml").write_text("x: 1\n")
    out = tmp_path / "m.json"
    result = CliRunner().invoke(
        app,
        ["evaluate", "--config", str(_write_cfg(tmp_path)), "--weights", "w.pt",
         "--data-yaml", str(tmp_path / "d.yaml"), "--out", str(out)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert seen == [(Path("w.pt"), tmp_path / "d.yaml", "detect")]
    assert DetectionMetrics.model_validate_json(out.read_text()).map50 == 0.5
    assert "mAP50" in result.stdout


def test_evaluate_pitch_summary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pm = PitchMetrics(
        pose_map50=0.9,
        pose_map50_95=0.8,
        mean_reprojection_error_m=None,
        frames_with_homography=0.7,
    )
    _fake_module(monkeypatch, "futbol_eye.training.evaluate", evaluate=lambda w, d, t: pm)
    (tmp_path / "d.yaml").write_text("x: 1\n")
    result = CliRunner().invoke(
        app,
        ["evaluate", "--config", str(_write_cfg(tmp_path, task="pose")), "--weights", "w.pt",
         "--data-yaml", str(tmp_path / "d.yaml"), "--out", str(tmp_path / "m.json")],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "n/a" in result.stdout


class _Client:
    def __init__(self) -> None:
        self.uploads: list[Path] = []
        self.repo_ids: list[str] = []

    def upload_folder(self, repo_id: str, folder: Path, commit_message: str) -> str:
        self.uploads.append(folder)
        self.repo_ids.append(repo_id)
        return "abc123"


def _publish_setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, _Client]:
    client = _Client()
    _fake_module(monkeypatch, "futbol_eye.training.hub_adapter", HfHubClient=lambda: client)
    monkeypatch.setenv("HF_TOKEN", "tok")
    folder = tmp_path / "pub"
    folder.mkdir()
    write_metrics_json(_detection(), folder / "metrics.json")
    return folder, client


def test_publish_without_yes_prompts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder, client = _publish_setup(monkeypatch, tmp_path)
    result = CliRunner().invoke(
        app, ["publish", "--config", str(_write_cfg(tmp_path)), "--folder", str(folder)],
        input="n\n",
    )  # fmt: skip
    assert result.exit_code == 0
    assert "Publish" in result.stdout
    assert "Not published." in result.stdout
    assert client.uploads == []


def test_publish_yes_calls_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder, client = _publish_setup(monkeypatch, tmp_path)
    result = CliRunner().invoke(
        app,
        ["publish", "--config", str(_write_cfg(tmp_path)), "--folder", str(folder), "--yes",
         "--wandb-url", "https://wandb.ai/x"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert client.uploads == [folder]
    assert "abc123" in result.stdout
    assert (folder / "README.md").read_text().strip() != ""


def test_publish_repo_id_overrides_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder, client = _publish_setup(monkeypatch, tmp_path)
    cfg_path = _write_cfg(tmp_path)
    base = ["publish", "--config", str(cfg_path), "--folder", str(folder), "--yes"]
    assert CliRunner().invoke(app, base).exit_code == 0
    result = CliRunner().invoke(app, [*base, "--repo-id", "someone/detector"])
    assert result.exit_code == 0, result.output
    assert client.repo_ids[1] == "someone/detector"
    assert client.repo_ids[0] != "someone/detector"


def test_publish_missing_hf_token_exits_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder, client = _publish_setup(monkeypatch, tmp_path)
    monkeypatch.delenv("HF_TOKEN")
    result = CliRunner().invoke(
        app, ["publish", "--config", str(_write_cfg(tmp_path)), "--folder", str(folder), "--yes"]
    )
    assert result.exit_code == 2
    assert "HF_TOKEN" in result.output
    assert client.uploads == []


def test_train_relative_data_root_gives_absolute_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _patch_train(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROBOFLOW_API_KEY", "rf")
    monkeypatch.setenv("WANDB_API_KEY", "wb")
    result = CliRunner().invoke(
        app,
        ["train", "detect", "--config", str(_write_cfg(tmp_path)), "--runs-root", "r",
         "--data-root", "rel"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert calls.download[0][1].is_absolute()
    assert calls.train[0][1].is_absolute()
    assert str(calls.train[0][1]) in result.stdout


def test_train_missing_data_yaml_exits_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _patch_train(monkeypatch, tmp_path)
    _fake_module(
        monkeypatch,
        "futbol_eye.training.roboflow_adapter",
        download_dataset=lambda spec, dest, api_key: dest,
    )
    monkeypatch.setenv("ROBOFLOW_API_KEY", "rf")
    monkeypatch.setenv("WANDB_API_KEY", "wb")
    result = CliRunner().invoke(
        app,
        ["train", "detect", "--config", str(_write_cfg(tmp_path)), "--runs-root", "r",
         "--data-root", str(tmp_path / "d")],
    )  # fmt: skip
    assert result.exit_code == 2
    assert "error:" in result.output


def test_secrets_never_echoed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _patch_train(monkeypatch, tmp_path)
    monkeypatch.setenv("ROBOFLOW_API_KEY", "SECRET-RF")
    monkeypatch.setenv("WANDB_API_KEY", "SECRET-WB")
    result = CliRunner().invoke(
        app,
        ["train", "detect", "--config", str(_write_cfg(tmp_path)), "--runs-root", "r",
         "--data-root", str(tmp_path / "d")],
    )  # fmt: skip
    assert result.exit_code == 0
    assert "SECRET" not in result.output


def test_evaluate_relative_data_yaml_made_absolute_and_out_dir_created(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[Path] = []

    def fake_eval(weights: Path, data_yaml: Path, task: str) -> DetectionMetrics:
        seen.append(data_yaml)
        return _detection()

    _fake_module(monkeypatch, "futbol_eye.training.evaluate", evaluate=fake_eval)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "d.yaml").write_text("x: 1\n")
    out = tmp_path / "new" / "sub" / "m.json"
    result = CliRunner().invoke(
        app,
        ["evaluate", "--config", str(_write_cfg(tmp_path)), "--weights", "w.pt",
         "--data-yaml", "d.yaml", "--out", str(out)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert seen[0].is_absolute()
    assert out.is_file()


def test_evaluate_missing_data_yaml_exits_2(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        ["evaluate", "--config", str(_write_cfg(tmp_path)), "--weights", "w.pt",
         "--data-yaml", str(tmp_path / "none.yaml"), "--out", str(tmp_path / "m.json")],
    )  # fmt: skip
    assert result.exit_code == 2
    assert "error:" in result.output


@pytest.mark.parametrize("pre_existing", [False, True])
def test_publish_declined_leaves_readme_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pre_existing: bool
) -> None:
    folder, client = _publish_setup(monkeypatch, tmp_path)
    if pre_existing:
        (folder / "README.md").write_text("old")
    result = CliRunner().invoke(
        app, ["publish", "--config", str(_write_cfg(tmp_path)), "--folder", str(folder)],
        input="n\n",
    )  # fmt: skip
    assert result.exit_code == 0
    assert "README.md" in result.stdout
    assert client.uploads == []
    if pre_existing:
        assert (folder / "README.md").read_text() == "old"
    else:
        assert not (folder / "README.md").exists()


def test_publish_missing_folder_exits_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _publish_setup(monkeypatch, tmp_path)
    result = CliRunner().invoke(
        app,
        ["publish", "--config", str(_write_cfg(tmp_path)), "--folder", str(tmp_path / "nope"),
         "--yes"],
    )  # fmt: skip
    assert result.exit_code == 2
    assert "error:" in result.output


def test_publish_missing_metrics_exits_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder, client = _publish_setup(monkeypatch, tmp_path)
    (folder / "metrics.json").unlink()
    result = CliRunner().invoke(
        app, ["publish", "--config", str(_write_cfg(tmp_path)), "--folder", str(folder), "--yes"]
    )
    assert result.exit_code == 2
    assert "error:" in result.output
    assert client.uploads == []


def test_publish_invalid_metrics_exits_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder, _ = _publish_setup(monkeypatch, tmp_path)
    (folder / "metrics.json").write_text("{not json")
    result = CliRunner().invoke(
        app, ["publish", "--config", str(_write_cfg(tmp_path)), "--folder", str(folder), "--yes"]
    )
    assert result.exit_code == 2
    assert "error:" in result.output


def test_publish_task_metrics_mismatch_exits_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder, _ = _publish_setup(monkeypatch, tmp_path)
    result = CliRunner().invoke(
        app,
        ["publish", "--config", str(_write_cfg(tmp_path, task="pose")), "--folder", str(folder),
         "--yes"],
    )  # fmt: skip
    assert result.exit_code == 2
    assert "error:" in result.output


def test_train_relative_runs_root_reaches_adapter_absolute(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _patch_train(monkeypatch, tmp_path)
    monkeypatch.setenv("ROBOFLOW_API_KEY", "rf")
    monkeypatch.setenv("WANDB_API_KEY", "wb")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        app,
        ["train", "detect", "--config", str(_write_cfg(tmp_path)), "--runs-root", "runs"],
    )
    assert result.exit_code == 0, result.output
    runs_root = calls.train[0][2]
    assert runs_root.is_absolute()
    assert runs_root == (tmp_path / "runs").resolve()


# --- analyze ---------------------------------------------------------------------------


CHECK_FRAME_RATE = "futbol_eye.io.frame_rate.check_constant_frame_rate"


def _patch_pipeline(
    monkeypatch: pytest.MonkeyPatch, analyze: Any, build_error: Exception | None = None
) -> list[Any]:
    """Fake probe, component building and the pipeline; returns the settings built from."""
    built: list[Any] = []

    def fake_build(settings: Any) -> str:
        built.append(settings)
        if build_error is not None:
            raise build_error
        return "components"

    monkeypatch.setattr("futbol_eye.io.video.probe", lambda _path: VideoInfo(25.0, 64, 48, 10))
    monkeypatch.setattr(CHECK_FRAME_RATE, lambda *_: None)
    monkeypatch.setattr(components, "build_components", fake_build)
    monkeypatch.setattr("futbol_eye.pipeline.analyze_clip", analyze)
    return built


def _video(tmp_path: Path) -> Path:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    return video


def _never_called(*_: Any, **__: Any) -> None:
    raise AssertionError("analyze_clip must not run")


def test_analyze_invokes_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    out = tmp_path / "nested" / "out"
    calls: list[tuple[Any, ...]] = []

    def fake_analyze(vid: Path, out_dir: Path, comps: Any, cfg: Any, **_: Any) -> ClipResult:
        calls.append((vid, out_dir, comps, cfg, out_dir.is_dir()))
        return ClipResult(
            annotated=out_dir / "annotated.mp4",
            radar=out_dir / "radar.json",
            stats=out_dir / "stats.json",
            heatmap=out_dir / "heatmap.png",
            processing_seconds=12.5,
            reliable_homography_share=0.8,
        )

    built = _patch_pipeline(monkeypatch, fake_analyze)
    result = CliRunner().invoke(app, ["analyze", str(video), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert len(built) == 1
    assert calls[0][0] == video.resolve()
    assert calls[0][1] == out.resolve()
    assert calls[0][2] == "components"
    assert calls[0][4] is True
    for name in ("annotated.mp4", "radar.json", "stats.json", "heatmap.png"):
        assert str(out.resolve() / name) in result.stdout
    assert "processing time: 12.5 s" in result.stdout
    assert "reliable homography: 80%" in result.stdout


def test_analyze_without_pitch_prints_only_the_written_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_analyze(_vid: Path, out_dir: Path, *_: Any) -> ClipResult:
        return ClipResult(
            annotated=out_dir / "annotated.mp4",
            radar=None,
            stats=out_dir / "stats.json",
            heatmap=None,
            processing_seconds=12.5,
            reliable_homography_share=None,
        )

    _patch_pipeline(monkeypatch, fake_analyze)
    out = tmp_path / "out"
    result = CliRunner().invoke(app, ["analyze", str(_video(tmp_path)), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        str(out.resolve() / "annotated.mp4"),
        str(out.resolve() / "stats.json"),
        "processing time: 12.5 s",
    ]


def test_analyze_invalid_video_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")

    def fake_analyze(*_: Any, **__: Any) -> None:
        raise InvalidVideoError("cannot open video")

    _patch_pipeline(monkeypatch, fake_analyze)
    result = CliRunner().invoke(app, ["analyze", str(video), "--out", str(tmp_path / "o")])
    assert result.exit_code == 2
    assert "error: cannot open video" in result.output


def test_analyze_missing_video_exits_2(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["analyze", str(tmp_path / "nope.mp4"), "--out", str(tmp_path / "o")]
    )
    assert result.exit_code == 2
    assert "error:" in result.output


def test_analyze_unreadable_video_exits_2_before_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real probe runs: b"x" is not a video.
    monkeypatch.setattr(components, "build_components", _never_called)
    monkeypatch.setattr("futbol_eye.pipeline.analyze_clip", _never_called)
    out = tmp_path / "o"
    result = CliRunner().invoke(app, ["analyze", str(_video(tmp_path)), "--out", str(out)])
    assert result.exit_code == 2
    assert "error: cannot open" in result.output
    assert not out.exists()


@pytest.mark.parametrize(
    "error",
    [
        VariableFrameRateError("The video has a variable frame rate."),
        FfprobeMissingError("ffprobe was not found on PATH"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_analyze_failed_frame_rate_check_exits_2_before_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    built = _patch_pipeline(monkeypatch, _never_called)

    def fail(*_: Any) -> None:
        raise error

    monkeypatch.setattr(CHECK_FRAME_RATE, fail)
    out = tmp_path / "o"
    result = CliRunner().invoke(app, ["analyze", str(_video(tmp_path)), "--out", str(out)])
    assert result.exit_code == 2
    assert f"error: {error}" in result.output
    assert built == []
    assert not out.exists()


def test_analyze_model_resolution_error_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_pipeline(monkeypatch, _never_called, ValueError("pitch_revision is not pinned"))
    out = tmp_path / "o"
    result = CliRunner().invoke(app, ["analyze", str(_video(tmp_path)), "--out", str(out)])
    assert result.exit_code == 2
    assert "error: pitch_revision is not pinned" in result.output
    assert not out.exists()


def test_analyze_exits_2_when_the_weights_cannot_be_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = WeightsDownloadError("cannot download user/repo@abc: ConnectError: no route to host")
    _patch_pipeline(monkeypatch, _never_called, error)
    out = tmp_path / "o"
    result = CliRunner().invoke(app, ["analyze", str(_video(tmp_path)), "--out", str(out)])
    assert result.exit_code == 2
    assert f"error: {error}" in result.output
    assert not out.exists()


def test_analyze_without_ml_extra_exits_2_with_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = ModuleNotFoundError("No module named 'ultralytics'", name="ultralytics")
    _patch_pipeline(monkeypatch, _never_called, error)
    result = CliRunner().invoke(
        app, ["analyze", str(_video(tmp_path)), "--out", str(tmp_path / "o")]
    )
    assert result.exit_code == 2
    assert "error: No module named 'ultralytics'" in result.output
    assert "pip install 'futbol-eye[ml]'" in result.output


def test_analyze_out_is_a_file_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built = _patch_pipeline(monkeypatch, _never_called)
    out = tmp_path / "out"
    out.write_text("not a folder")
    result = CliRunner().invoke(app, ["analyze", str(_video(tmp_path)), "--out", str(out)])
    assert result.exit_code == 2
    assert "not a directory" in result.output
    assert built == []


def test_analyze_unexpected_error_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError("boom")

    _patch_pipeline(monkeypatch, broken)
    result = CliRunner().invoke(
        app, ["analyze", str(_video(tmp_path)), "--out", str(tmp_path / "o")]
    )
    assert result.exit_code != 2
    assert isinstance(result.exception, RuntimeError)


def _cli_settings(tmp_path: Path) -> Any:
    return Settings(storage=StorageConfig(root=tmp_path / "data"), log_level="WARNING")


@pytest.fixture
def log_levels(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    levels: list[str] = []
    monkeypatch.setattr("futbol_eye.logging.configure_logging", levels.append)
    return levels


def test_api_command_calls_uvicorn(monkeypatch: pytest.MonkeyPatch, log_levels: list[str]) -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr("futbol_eye.config.load_settings", lambda: _cli_settings(Path("x")))
    result = CliRunner().invoke(app, ["api", "--host", "0.0.0.0", "--port", "9001"])
    assert result.exit_code == 0, result.output
    ((args, kwargs),) = calls
    assert args == ("futbol_eye.api.main:create_app_from_settings",)
    assert kwargs["factory"] is True
    assert kwargs["host"] == "0.0.0.0"
    assert kwargs["port"] == 9001
    assert kwargs["log_config"] is None
    assert log_levels == ["WARNING"]


def test_api_command_defaults_to_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: calls.append(k))
    monkeypatch.setattr("futbol_eye.config.load_settings", lambda: _cli_settings(Path("x")))
    assert CliRunner().invoke(app, ["api"]).exit_code == 0
    assert calls[0]["host"] == "127.0.0.1"
    assert calls[0]["port"] == 8000


class _WorkerCalls:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.queues: list[Any] = []
        self.work_level: str | None = None


def _patch_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _WorkerCalls:
    calls = _WorkerCalls()
    settings = _cli_settings(tmp_path)
    monkeypatch.setattr("futbol_eye.config.load_settings", lambda: settings)
    monkeypatch.setattr("redis.Redis.from_url", lambda url: FakeRedis())
    monkeypatch.setattr(
        store.LocalArtifactStore,
        "purge_older_than",
        lambda self, seconds, now: calls.events.append(f"purge:{seconds}") or 0,
    )
    monkeypatch.setattr(
        components,
        "download_weights",
        lambda received: calls.events.append("download") if received is settings else None,
    )

    class FakeWorker:
        def __init__(self, queues: Any, connection: Any) -> None:
            calls.queues = queues
            calls.events.append("worker")

        def work(self, logging_level: str | None = None) -> bool:
            calls.events.append("work")
            calls.work_level = logging_level
            return True

    monkeypatch.setattr(rq_worker, "JobWorker", FakeWorker)
    return calls


def test_worker_command_purges_and_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, log_levels: list[str]
) -> None:
    calls = _patch_worker(monkeypatch, tmp_path)
    result = CliRunner().invoke(app, ["worker"])
    assert result.exit_code == 0, result.output
    assert log_levels == ["WARNING"]
    assert calls.work_level == "WARNING"
    assert calls.events == ["purge:86400", "download", "worker", "work"]
    assert [q.name for q in calls.queues] == ["analysis"]


def test_worker_command_exits_2_without_ml_extra(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _patch_worker(monkeypatch, tmp_path)

    def missing(_: Settings) -> None:
        raise ModuleNotFoundError("No module named 'ultralytics'")

    monkeypatch.setattr(components, "download_weights", missing)
    result = CliRunner().invoke(app, ["worker"])
    assert result.exit_code == 2
    assert "ml extra" in result.output
    assert "work" not in calls.events


def test_worker_command_exits_2_on_an_unusable_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _patch_worker(monkeypatch, tmp_path)

    def unpinned(_: Settings) -> None:
        raise ValueError("detector revision must be a 40-character lowercase hex commit SHA")

    monkeypatch.setattr(components, "download_weights", unpinned)
    result = CliRunner().invoke(app, ["worker"])
    assert result.exit_code == 2
    assert "error: detector revision" in result.output
    assert "work" not in calls.events


def test_worker_command_exits_2_when_the_weights_cannot_be_downloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _patch_worker(monkeypatch, tmp_path)

    def unreachable(_: Settings) -> None:
        raise WeightsDownloadError("cannot download user/repo@abc: ConnectError: no route to host")

    monkeypatch.setattr(components, "download_weights", unreachable)
    result = CliRunner().invoke(app, ["worker"])
    assert result.exit_code == 2
    assert "error: cannot download user/repo@abc: ConnectError: no route to host" in result.output
    assert "Traceback" not in result.output
    assert "work" not in calls.events


def test_worker_survives_a_failing_startup_purge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _patch_worker(monkeypatch, tmp_path)

    def broken(self: Any, seconds: float, now: float) -> int:
        raise OSError("disk gone")

    monkeypatch.setattr(store.LocalArtifactStore, "purge_older_than", broken)
    result = CliRunner().invoke(app, ["worker"])
    assert result.exit_code == 0, result.output
    assert calls.events == ["download", "worker", "work"]


@pytest.mark.parametrize("command", ["analyze", "api", "render-demo", "worker"])
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("FUTBOL_EYE_QUEUE__PURGE_INTERVAL_S", "-5"),
        ("FUTBOL_EYE_PIPELINE", "{not json"),
        ("FUTBOL_EYE_CONFIG_FILE", "missing.yaml"),
        ("FUTBOL_EYE_CONFIG_FILE", "broken.yaml"),
    ],
)
def test_commands_exit_2_on_invalid_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str, name: str, value: str
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("broken.yaml").write_text("pipeline: [1", encoding="utf-8")
    monkeypatch.setenv(name, value)
    monkeypatch.setattr("futbol_eye.config.load_settings", Settings)
    catalog = Path(__file__).parents[2] / "demo" / "clips.yaml"
    args = {
        "analyze": [str(_video(tmp_path)), "--out", "out"],
        "render-demo": ["--catalog", str(catalog), "--sources", "sources", "--out", "out"],
    }
    result = CliRunner().invoke(app, [command, *args.get(command, [])])
    assert result.exit_code == 2
    assert "invalid configuration" in result.output
    assert "Traceback" not in result.output
