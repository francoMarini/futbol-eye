"""Smoke test of the static demo page: `uv run --group space pytest -m space tests/space`.

It needs Playwright's Chromium (`uv run --group space playwright install chromium`), or an
installed browser chosen with FUTBOL_EYE_SPACE_CHANNEL, for example `chrome`. The page is served
with small made-up clips, in WebM because Chromium has no H.264 decoder.
"""

import json
import os
import re
import shutil
import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, Locator, Page, Route, expect, sync_playwright

pytestmark = pytest.mark.space

SPACE = Path(__file__).parents[2] / "space"
FIXTURES = Path(__file__).parent / "fixtures"
LICENSE_URL = "https://creativecommons.org/licenses/by/3.0/"


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture(scope="module")
def base_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    root = tmp_path_factory.mktemp("space")
    shutil.copytree(SPACE, root, dirs_exist_ok=True)
    shutil.copytree(FIXTURES, root, dirs_exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(_QuietHandler, directory=root)) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        yield f"http://127.0.0.1:{server.server_port}/"
        server.shutdown()
        thread.join()


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=os.environ.get("FUTBOL_EYE_SPACE_CHANNEL"))
        yield browser
        browser.close()


@pytest.fixture
def page(browser: Browser, base_url: str) -> Iterator[Page]:
    """A blank page whose relative URLs resolve to the demo; web fonts are stubbed."""
    with browser.new_context(base_url=base_url) as context:
        context.route(
            re.compile("^https://"), lambda route: route.fulfill(content_type="text/css", body="")
        )
        yield context.new_page()


def _clip_button(page: Page, name: str) -> Locator:
    return page.get_by_role("navigation").get_by_role("button", name=name)


def _expect_clip_one(page: Page) -> None:
    expect(page.locator("#match")).to_have_text("Alfa v Beta")
    # 60.5 % and 39.5 % in the data: rounded one by one they would add up to 101.
    expect(page.locator("#share")).to_have_text("61%Blue team39%Yellow team")
    expect(page.locator("video")).to_have_attribute("src", "clips/one/annotated.webm")


def _expect_clip_two(page: Page) -> None:
    expect(page.locator("#match")).to_have_text("Gamma v Delta")
    expect(page.locator("#share")).to_have_text("0%Black team100%Red team")
    expect(page.locator("video")).to_have_attribute("src", "clips/two/annotated.webm")


def test_page_lists_clips_with_attribution(page: Page) -> None:
    page.goto("./")

    clips = page.locator("nav > div")
    expect(clips).to_have_count(2)
    # The markup in the first author's name must show up as text.
    for clip, name, author, source in (
        (clips.nth(0), "Alfa v Beta", "Alfa <b>TV</b>", "https://example.org/one"),
        (clips.nth(1), "Gamma v Delta", "Gamma Media", "https://example.org/two"),
    ):
        expect(clip.get_by_role("button")).to_have_text(name)
        expect(clip.get_by_role("link", name=author)).to_have_attribute("href", source)
        expect(clip.get_by_role("link", name="CC BY 3.0")).to_have_attribute("href", LICENSE_URL)


def test_only_https_links_are_followed(page: Page) -> None:
    manifest = json.loads((FIXTURES / "manifest.json").read_text())
    manifest["clips"][0]["source_url"] = "javascript:alert(1)"
    page.route("**/manifest.json", lambda route: route.fulfill(json=manifest))

    page.goto("./")

    clip = page.locator("nav > div").first
    expect(clip).to_contain_text("Alfa <b>TV</b>")
    expect(clip.get_by_role("link")).to_have_text(["CC BY 3.0"])


def test_stats_match_the_fixture(page: Page) -> None:
    page.goto("./")

    _expect_clip_one(page)
    expect(page.locator("#possession")).to_contain_text("an estimate for these 18 seconds")
    expect(page.locator("#credit")).to_have_text(
        "Video by Alfa <b>TV</b>, CC BY 3.0. Cut to 18 s, sound removed, analysis drawn on top. "
        "Processed in 412 s on CPU."
    )
    tables = page.get_by_role("table")
    expect(tables).to_have_count(2)
    expect(tables.nth(0).locator("caption")).to_have_text("Blue team")
    expect(tables.nth(0).locator("tbody tr")).to_have_text(["#717.5 s", "#34.0 s"])
    expect(tables.nth(1).locator("caption")).to_have_text("Yellow team")
    expect(tables.nth(1).locator("tbody tr")).to_have_text(["#1210.0 s"])


def test_a_clip_where_nobody_had_the_ball(page: Page) -> None:
    stats = json.loads((FIXTURES / "clips/one/stats.json").read_text()) | {"possession": {}}
    page.route("**/one/stats.json", lambda route: route.fulfill(json=stats))

    page.goto("./")

    expect(page.locator("#no-possession")).to_be_visible()
    expect(page.locator("#share")).to_be_hidden()
    expect(page.get_by_role("table")).to_have_count(2)
    expect(page.locator("body")).not_to_contain_text("NaN")


def test_switching_clip_updates_video_and_stats(page: Page) -> None:
    page.goto("./")
    _expect_clip_one(page)
    one, two = _clip_button(page, "Alfa v Beta"), _clip_button(page, "Gamma v Delta")
    expect(one).to_have_attribute("aria-pressed", "true")
    assert page.locator("video").evaluate("video => video.paused")

    two.click()

    _expect_clip_two(page)
    expect(one).to_have_attribute("aria-pressed", "false")
    expect(two).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#tracks")).to_contain_text("in the 16 s clip")
    expect(page.locator("#credit")).to_contain_text("Gamma Media")
    page.wait_for_function("document.querySelector('video').videoWidth === 160")


def test_a_slow_answer_does_not_replace_the_clip_chosen_after_it(page: Page) -> None:
    page.goto("./")
    _expect_clip_one(page)
    held: list[Route] = []
    page.route("**/two/stats.json", held.append)

    with page.expect_request("**/two/stats.json"):
        _clip_button(page, "Gamma v Delta").click()
    _expect_clip_one(page)
    with page.expect_response("**/one/stats.json"):
        _clip_button(page, "Alfa v Beta").click()
    # An unusable late answer, because the page logs it: that tells when it was handled.
    with page.expect_console_message(lambda message: "two/stats.json" in message.text):
        held[0].fulfill(json={})

    _expect_clip_one(page)
    expect(_clip_button(page, "Alfa v Beta")).to_have_attribute("aria-pressed", "true")


@pytest.mark.parametrize("answer", [{"status": 404}, {"json": {}}], ids=["missing", "malformed"])
def test_unusable_stats_are_reported(page: Page, answer: dict[str, Any]) -> None:
    page.route("**/two/stats.json", lambda route: route.fulfill(**answer))
    page.goto("./")
    _expect_clip_one(page)

    _clip_button(page, "Gamma v Delta").click()

    expect(page.locator("#stats-error")).to_be_visible()
    expect(page.locator("#match")).to_have_text("Gamma v Delta")
    expect(page.locator("video")).to_have_attribute("src", "clips/two/annotated.webm")
    expect(page.locator("#credit")).to_contain_text("Video by Gamma Media, CC BY 3.0.")
    expect(page.locator("#possession")).to_be_hidden()
    expect(page.locator("#tracks")).to_be_hidden()

    _clip_button(page, "Alfa v Beta").click()

    _expect_clip_one(page)
    expect(page.locator("#stats-error")).to_be_hidden()
    expect(page.locator("#tracks")).to_be_visible()


def test_missing_manifest_is_reported(page: Page) -> None:
    page.route("**/manifest.json", lambda route: route.fulfill(status=404))

    page.goto("./")

    expect(page.get_by_role("alert")).to_have_text(re.compile("could not be loaded"))
    expect(page.locator("video")).to_be_hidden()


def test_no_console_errors(page: Page) -> None:
    problems: list[str] = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on(
        "console",
        lambda message: problems.append(message.text) if message.type != "log" else None,
    )

    page.goto("./")
    _expect_clip_one(page)
    _clip_button(page, "Gamma v Delta").click()
    _expect_clip_two(page)
    page.wait_for_load_state("networkidle")

    assert problems == []
