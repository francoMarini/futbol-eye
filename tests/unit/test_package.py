import json
import subprocess
import sys

import futbol_eye


def test_version_is_semver() -> None:
    parts = futbol_eye.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


_SUBPACKAGES = ("domain", "pitch", "ball", "metrics", "teams", "render", "pipeline")
_HEAVY = ("torch", "ultralytics", "transformers", "umap", "trackers", "roboflow", "wandb")


def test_subpackages_reexport_public_api_without_heavy_imports() -> None:
    # A fresh interpreter, so modules imported by other tests do not hide a heavy import.
    code = (
        "import importlib, json, sys\n"
        f"subs = {_SUBPACKAGES!r}\n"
        "out = {}\n"
        "for name in subs:\n"
        "    mod = importlib.import_module('futbol_eye.' + name)\n"
        "    names = list(getattr(mod, '__all__', []))\n"
        "    out[name] = [names, [n for n in names if not hasattr(mod, n)]]\n"
        "importlib.import_module('futbol_eye.components')\n"
        f"out['heavy'] = [m for m in {_HEAVY!r} if m in sys.modules]\n"
        "print(json.dumps(out))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    report = json.loads(result.stdout)
    assert report.pop("heavy") == []
    for name, (exported, missing) in report.items():
        assert exported, f"futbol_eye.{name} has no __all__"
        assert missing == [], f"futbol_eye.{name}.__all__ lists missing names {missing}"


def test_the_source_download_imports_neither_opencv_nor_the_pipeline() -> None:
    code = (
        "import json, sys\n"
        "import futbol_eye.demo.sources\n"
        "names = ('cv2', 'futbol_eye.pipeline', 'futbol_eye.demo.render')\n"
        "print(json.dumps([m for m in names if m in sys.modules]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert json.loads(result.stdout) == []
