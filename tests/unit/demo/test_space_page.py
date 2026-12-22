"""What the static page in `space/` repeats from the Python code, and the fixtures of its tests."""

import re
from pathlib import Path

from futbol_eye.config import MetricsConfig, RenderConfig
from futbol_eye.demo.manifest import Manifest
from futbol_eye.domain.types import KitColor
from futbol_eye.render.palette import bgr_to_hex
from futbol_eye.render.schemas import StatsDoc

ROOT = Path(__file__).resolve().parents[3]
SPACE = ROOT / "space"
FIXTURES = ROOT / "tests" / "space" / "fixtures"


def test_the_page_names_every_kit_colour() -> None:
    script = (SPACE / "js" / "stats.js").read_text(encoding="utf-8")
    table = re.search(r"KIT_COLOR_NAMES = \{(.*?)\}", script, re.DOTALL)
    assert table is not None
    names = dict(re.findall(r"'(#[0-9a-f]{6})': '(\w+)'", table[1]))

    colors = RenderConfig().kit_colors_bgr
    assert names == {bgr_to_hex(colors.of(kit)): kit.value.capitalize() for kit in KitColor}


def test_the_page_states_the_configured_minimum_track_length() -> None:
    page = (SPACE / "index.html").read_text(encoding="utf-8")
    assert f"for tracks of {MetricsConfig().summary_min_visible_s:g} s or more" in page


def test_the_smoke_test_fixtures_follow_the_schemas() -> None:
    manifest = Manifest.model_validate_json((FIXTURES / "manifest.json").read_text())
    for clip in manifest.clips:
        StatsDoc.model_validate_json((FIXTURES / clip.stats).read_text())
        assert (FIXTURES / clip.video).is_file()
        assert (FIXTURES / clip.poster).is_file()
