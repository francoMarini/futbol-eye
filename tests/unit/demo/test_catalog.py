from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest
import yaml
from pydantic import ValidationError

from futbol_eye.demo.catalog import DemoClip, load_catalog

CATALOG = Path(__file__).resolve().parents[3] / "demo" / "clips.yaml"


def _entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "slug": "dob",
        "title": "A match",
        "match": "One v Two",
        "source_url": "https://commons.wikimedia.org/wiki/File:A.webm",
        "download_url": "https://upload.wikimedia.org/a.720p.vp9.webm",
        "start_s": 324,
        "duration_s": 18,
        "source_duration_s": 2778,
        "license": "CC-BY-3.0",
        "attribution": "NK Nafta 1903",
        "license_url": "https://creativecommons.org/licenses/by/3.0/",
    }
    return entry | overrides


def _write(tmp_path: Path, entries: list[dict[str, Any]]) -> Path:
    path = tmp_path / "clips.yaml"
    path.write_text(yaml.safe_dump(entries), encoding="utf-8")
    return path


def test_catalog_has_four_clips_from_distinct_matches() -> None:
    clips = load_catalog(CATALOG)
    assert [clip.slug for clip in clips] == ["dob", "ilirija", "bravo", "beltinci"]
    assert len({clip.source_url for clip in clips}) == 4


def test_catalog_has_the_approved_short_names() -> None:
    assert [clip.match for clip in load_catalog(CATALOG)] == [
        "Nafta 1903 v Roltek Dob",
        "Nafta 1903 v Ilirija 1911",
        "Bravo v Nafta 1903",
        "Nafta 1903 v Beltinci",
    ]


def test_catalog_has_the_approved_segments() -> None:
    clips = load_catalog(CATALOG)
    assert [clip.start_s for clip in clips] == [324, 78, 1134, 2688]
    assert [clip.duration_s for clip in clips] == [18, 18, 18, 18]
    assert [clip.source_duration_s for clip in clips] == [2778, 2716, 2717, 2778]
    assert all(clip.download_url.endswith(".720p.vp9.webm") for clip in clips)
    assert {clip.attribution for clip in clips} == {"NK Nafta 1903"}
    assert {clip.license_url for clip in clips} == {"https://creativecommons.org/licenses/by/3.0/"}


def test_each_download_url_is_the_file_of_its_source_page() -> None:
    for clip in load_catalog(CATALOG):
        filename = unquote(clip.source_url).partition("File:")[2]
        assert filename, clip.slug
        assert filename in unquote(clip.download_url), clip.slug


@pytest.mark.parametrize("duration_s", [15, 20])
def test_durations_between_15_and_20(duration_s: float) -> None:
    assert DemoClip.model_validate(_entry(duration_s=duration_s)).duration_s == duration_s


@pytest.mark.parametrize("duration_s", [14.9, 20.1, 0, -18, float("nan"), float("inf")])
def test_durations_outside_15_to_20_are_rejected(duration_s: float) -> None:
    with pytest.raises(ValidationError, match="duration_s"):
        DemoClip.model_validate(_entry(duration_s=duration_s))


@pytest.mark.parametrize("start_s", [-1, float("nan"), float("inf")])
def test_bad_start_is_rejected(start_s: float) -> None:
    with pytest.raises(ValidationError, match="start_s"):
        DemoClip.model_validate(_entry(start_s=start_s))


def test_a_segment_may_end_with_its_source() -> None:
    clip = DemoClip.model_validate(_entry(source_duration_s=342))
    assert clip.start_s + clip.duration_s == clip.source_duration_s


@pytest.mark.parametrize("source_duration_s", [341.9, 0, -1, float("nan"), float("inf"), None])
def test_a_segment_outside_its_source_is_rejected(source_duration_s: float | None) -> None:
    with pytest.raises(ValidationError, match="source_duration_s"):
        DemoClip.model_validate(_entry(source_duration_s=source_duration_s))


def test_the_source_duration_is_required() -> None:
    entry = _entry()
    del entry["source_duration_s"]
    with pytest.raises(ValidationError, match="source_duration_s"):
        DemoClip.model_validate(entry)


@pytest.mark.parametrize("license_id", ["CC-BY-SA-3.0", "CC-BY-4.0", "CC0-1.0", ""])
def test_licenses_allowed_only(license_id: str) -> None:
    with pytest.raises(ValidationError, match="license"):
        DemoClip.model_validate(_entry(license=license_id))


@pytest.mark.parametrize(
    "slug", ["", ".", "..", "../up", "a/b", "a\\b", "Dob", "a b", "-a", "a-", "a\n", "a" * 65]
)
def test_slug_that_is_unsafe_as_a_directory_name_is_rejected(slug: str) -> None:
    with pytest.raises(ValidationError, match="slug"):
        DemoClip.model_validate(_entry(slug=slug))


@pytest.mark.parametrize("field", ["source_url", "download_url", "license_url"])
@pytest.mark.parametrize("url", ["", "http://example.org/a", "file:///etc/passwd", "a.webm"])
def test_urls_must_be_https(field: str, url: str) -> None:
    with pytest.raises(ValidationError, match=field):
        DemoClip.model_validate(_entry(**{field: url}))


@pytest.mark.parametrize("field", ["title", "match", "attribution"])
@pytest.mark.parametrize("text", ["", "   "])
def test_blank_text_is_rejected(field: str, text: str) -> None:
    with pytest.raises(ValidationError, match=field):
        DemoClip.model_validate(_entry(**{field: text}))


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, [_entry(bogus=1)])
    with pytest.raises(ValidationError, match="bogus"):
        load_catalog(path)


def test_clips_are_frozen() -> None:
    clip = DemoClip.model_validate(_entry())
    with pytest.raises(ValidationError):
        clip.slug = "other"


def test_slugs_are_unique(tmp_path: Path) -> None:
    path = _write(tmp_path, [_entry(), _entry(title="Another match")])
    with pytest.raises(ValueError, match="duplicate clip slug: dob"):
        load_catalog(path)


@pytest.mark.parametrize("text", ["", "[]\n"])
def test_an_empty_catalogue_is_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "clips.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="catalogue is empty"):
        load_catalog(path)


@pytest.mark.parametrize("text", ["clips: []\n"])
def test_a_file_that_is_not_a_list_is_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "clips.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_catalog(path)
