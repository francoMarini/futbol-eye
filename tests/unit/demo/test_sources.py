"""The source download, against a local HTTP server and without real pauses."""

import functools
import sys
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import httpx2
import pytest
import yaml
from typer.testing import CliRunner, Result

from futbol_eye.cli import app
from futbol_eye.demo import sources
from futbol_eye.demo.catalog import DemoClip, load_catalog
from futbol_eye.demo.sources import SourceFetchError, fetch_sources, needed_bytes

CATALOG = Path(__file__).resolve().parents[3] / "demo" / "clips.yaml"
RANGE = 100
EXTRA = 30
BODY = bytes(range(256)) * 2  # 512 bytes: the first 60 % and EXTRA are 337 bytes


def _entry(slug: str = "one") -> dict[str, Any]:
    # (252 + 18 + 60) / 687.5 * 1.25 = 0.6 of the file is needed.
    return {
        "slug": slug,
        "title": "A match",
        "match": "One v Two",
        "source_url": f"https://example.org/{slug}",
        "download_url": f"https://media.example.org/{slug}%281%29.webm",
        "start_s": 252,
        "duration_s": 18,
        "source_duration_s": 687.5,
        "license": "CC-BY-3.0",
        "attribution": "NK Nafta 1903",
        "license_url": "https://creativecommons.org/licenses/by/3.0/",
    }


def _clip(slug: str = "one") -> DemoClip:
    return DemoClip.model_validate(_entry(slug))


class _Server(ThreadingHTTPServer):
    """Serves `body` in ranges. Tests change the answers through the attributes."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.body = BODY
        self.log: list[tuple[str, str, str | None]] = []  # method, path, Range
        self.agents: set[str | None] = set()
        self.status: dict[int, int] = {}  # request number -> status to answer with
        self.redirect_to: str | None = None
        self.content_range: str | None = None
        self.head_length: str | None = None  # announced instead of the real size
        self.cut_short_at: int | None = None  # request number whose body is truncated
        self.announce_cut = False  # whether Content-Length tells the truncated size


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def log_message(self, *_args: Any) -> None:
        pass

    def _answer(self, status: int, headers: dict[str, str]) -> None:
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()

    def _begin(self) -> bool:
        """Record the request; True when a redirect or a forced status answered it."""
        server = self.server
        server.log.append((self.command, self.path, self.headers["Range"]))
        server.agents.add(self.headers["User-Agent"])
        if server.redirect_to and not self.path.startswith("/moved"):
            self._answer(302, {"Location": server.redirect_to, "Content-Length": "0"})
            return True
        status = server.status.get(len(server.log))
        if status is not None:
            self._answer(status, {"Content-Length": "0"})
        return status is not None

    def do_HEAD(self) -> None:
        if not self._begin():
            length = self.server.head_length
            if length is None:
                length = str(len(self.server.body))
            self._answer(200, {"Content-Length": length} if length else {})

    def do_GET(self) -> None:
        if self._begin():
            return
        first, last = (int(n) for n in self.headers["Range"].removeprefix("bytes=").split("-"))
        body = self.server.body[first : last + 1]
        actual = f"bytes {first}-{last}/{len(self.server.body)}"
        announced = len(body)
        if self.server.cut_short_at == len(self.server.log):
            body = body[:10]
            announced = len(body) if self.server.announce_cut else announced
            self.close_connection = True
        self._answer(
            206,
            {
                "Content-Range": self.server.content_range or actual,
                "Content-Length": str(announced),
            },
        )
        self.wfile.write(body)


class _ToLocal(httpx2.BaseTransport):
    """Sends every https request to the local server, which speaks plain HTTP."""

    def __init__(self, port: int) -> None:
        self._port = port
        self._inner = httpx2.HTTPTransport()

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.scheme == "https"
        request.url = request.url.copy_with(scheme="http", host="127.0.0.1", port=self._port)
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Server]:
    monkeypatch.setattr(sources, "RANGE_BYTES", RANGE)
    monkeypatch.setattr(sources, "EXTRA_BYTES", EXTRA)
    with _Server() as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        yield server
        server.shutdown()
        thread.join()


def _fetch(server: _Server, out: Path, *clips: DemoClip) -> list[float]:
    """Run the download and return the pauses it asked for."""
    pauses: list[float] = []
    fetch_sources(
        list(clips) or [_clip()],
        out,
        lambda _slug, _done, _size: None,
        transport=_ToLocal(server.server_port),
        sleep=pauses.append,
    )
    return pauses


def test_only_the_needed_part_is_fetched_in_sequential_ranges(
    server: _Server, tmp_path: Path
) -> None:
    out = tmp_path / "new" / "sources"
    _fetch(server, out)
    path = "/one%281%29.webm"  # sent as the catalogue spells it
    assert server.log == [
        ("HEAD", path, None),
        ("GET", path, "bytes=0-99"),
        ("GET", path, "bytes=100-199"),
        ("GET", path, "bytes=200-299"),
        ("GET", path, "bytes=300-336"),
    ]
    assert server.agents == {"demo-source-fetch/1.0"}
    assert (out / "one.webm").read_bytes() == BODY[:337]
    assert [path.name for path in out.iterdir()] == ["one.webm"]


def test_a_download_smaller_than_one_range_takes_one_request(
    server: _Server, tmp_path: Path
) -> None:
    server.body = BODY[:100]  # 60 % and EXTRA are 90 bytes
    _fetch(server, tmp_path)
    assert [asked for _method, _path, asked in server.log] == [None, "bytes=0-89"]
    assert (tmp_path / "one.webm").read_bytes() == BODY[:90]


@pytest.mark.parametrize(
    ("size", "last_range"), [(60, "bytes=0-59"), (100, "bytes=0-99"), (512, "bytes=500-511")]
)
def test_a_download_can_go_to_the_last_byte_of_the_file(
    server: _Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int, last_range: str
) -> None:
    monkeypatch.setattr(sources, "EXTRA_BYTES", size)
    server.body = BODY[:size]
    _fetch(server, tmp_path)
    assert server.log[-1][2] == last_range
    assert (tmp_path / "one.webm").read_bytes() == BODY[:size]


def test_there_is_a_pause_between_all_requests_also_between_clips(
    server: _Server, tmp_path: Path
) -> None:
    pauses = _fetch(server, tmp_path, _clip("one"), _clip("two"))
    assert len(server.log) == 10
    assert pauses == [6.0] * 9
    assert (tmp_path / "two.webm").read_bytes() == BODY[:337]


def test_needed_bytes_follows_the_recipe() -> None:
    size = 600_000_000
    clips = {clip.slug: clip for clip in load_catalog(CATALOG)}
    # (324 + 18 + 60) / 2778 * 1.25 of the file, and 20 MB.
    assert needed_bytes(clips["dob"], size) == int(size * (402 / 2778 * 1.25)) + 20_000_000
    # The segment is near the end: everything.
    assert needed_bytes(clips["beltinci"], size) == size
    assert needed_bytes(clips["dob"], 1_000) == 1_000
    assert sources.RANGE_BYTES == 50_000_000


# Request 1 is the HEAD, request 3 the second range.
@pytest.mark.parametrize(
    ("number", "status"), [(1, 429), (1, 404), (2, 429), (3, 429), (3, 200), (3, 416), (3, 503)]
)
def test_a_refusal_stops_at_once(server: _Server, tmp_path: Path, number: int, status: int) -> None:
    server.status[number] = status
    with pytest.raises(SourceFetchError, match=rf"clip one: .*\b{status}\b"):
        _fetch(server, tmp_path, _clip("one"), _clip("two"))
    assert len(server.log) == number
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("content_range", ["bytes 0-99/999", "bytes 1-100/512", "nonsense"])
def test_an_unexpected_content_range_stops(
    server: _Server, tmp_path: Path, content_range: str
) -> None:
    server.content_range = content_range
    with pytest.raises(SourceFetchError, match=rf"clip one: .*{content_range}.*bytes 0-99/512"):
        _fetch(server, tmp_path)
    assert len(server.log) == 2
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("length", ["", "0"])  # "": no Content-Length at all
def test_a_missing_size_stops(server: _Server, tmp_path: Path, length: str) -> None:
    server.head_length = length
    with pytest.raises(SourceFetchError, match=r"clip one: .*size"):
        _fetch(server, tmp_path)
    assert len(server.log) == 1


@pytest.mark.parametrize("announced", [True, False])
def test_a_truncated_body_stops_and_keeps_an_earlier_source(
    server: _Server, tmp_path: Path, announced: bool
) -> None:
    server.announce_cut = announced
    (tmp_path / "one.webm").write_bytes(b"earlier")
    server.cut_short_at = 3
    with pytest.raises(SourceFetchError, match="clip one: "):
        _fetch(server, tmp_path)
    assert len(server.log) == 3
    assert [path.name for path in tmp_path.iterdir()] == ["one.webm"]
    assert (tmp_path / "one.webm").read_bytes() == b"earlier"


def test_https_redirects_are_followed(server: _Server, tmp_path: Path) -> None:
    server.redirect_to = "https://mirror.example.org/moved.webm"
    _fetch(server, tmp_path)
    assert server.log[-1] == ("GET", "/moved.webm", "bytes=300-336")
    assert (tmp_path / "one.webm").read_bytes() == BODY[:337]


def test_a_redirect_to_plain_http_is_not_followed(server: _Server, tmp_path: Path) -> None:
    server.redirect_to = f"http://127.0.0.1:{server.server_port}/moved.webm"
    with pytest.raises(SourceFetchError, match=r"clip one: .*not https"):
        _fetch(server, tmp_path)
    assert [path for _method, path, _range in server.log] == ["/one%281%29.webm"]


def _invoke(tmp_path: Path, out: Path) -> Result:
    catalog = tmp_path / "clips.yaml"
    catalog.write_text(yaml.safe_dump([_entry()]), encoding="utf-8")
    return CliRunner().invoke(
        app, ["fetch-demo-sources", "--catalog", str(catalog), "--out", str(out)]
    )


@pytest.fixture
def local_cli(server: _Server, monkeypatch: pytest.MonkeyPatch) -> _Server:
    fetch = functools.partial(
        fetch_sources, transport=_ToLocal(server.server_port), sleep=lambda _s: None
    )
    monkeypatch.setattr(sources, "fetch_sources", fetch)
    return server


@pytest.mark.usefixtures("local_cli")
def test_the_command_writes_the_sources(tmp_path: Path) -> None:
    result = _invoke(tmp_path, tmp_path / "out")
    assert result.exit_code == 0, result.output
    assert "one: 337 of 512 bytes" in result.output
    assert (tmp_path / "out" / "one.webm").is_file()


def test_the_command_reports_a_refusal(local_cli: _Server, tmp_path: Path) -> None:
    local_cli.status[2] = 429
    result = _invoke(tmp_path, tmp_path / "out")
    assert result.exit_code == 2
    assert "error: clip one:" in result.output
    assert "429" in result.output


@pytest.mark.usefixtures("local_cli")
def test_the_command_reports_an_unusable_output(tmp_path: Path) -> None:
    out = tmp_path / "file"
    out.write_text("")
    result = _invoke(tmp_path, out)
    assert result.exit_code == 2
    assert "error: " in result.output


def test_the_command_reports_a_bad_catalogue(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["fetch-demo-sources", "--catalog", str(tmp_path / "no.yaml"), "--out", str(tmp_path)]
    )
    assert result.exit_code == 2
    assert "cannot load the catalogue" in result.output


def test_the_command_names_the_extra_with_the_http_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "httpx2", None)
    monkeypatch.delitem(sys.modules, "futbol_eye.demo.sources")
    result = _invoke(tmp_path, tmp_path / "out")
    assert result.exit_code == 2
    assert "futbol-eye[ml]" in result.output
