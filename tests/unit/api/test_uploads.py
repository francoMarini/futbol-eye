from pathlib import Path

import pytest

from futbol_eye.api import uploads
from futbol_eye.api.uploads import MAX_PART_HEADER_BYTES, MalformedUpload


def _sink(tmp_path: Path) -> uploads._FileSink:
    sink = uploads._FileSink(tmp_path / "upload", limit_bytes=1024)
    sink.on_part_begin()
    return sink


def _feed(callback: object, total: int, chunk: int = 1024) -> None:
    data = b"a" * chunk
    for _ in range(total // chunk):
        callback(data, 0, chunk)  # type: ignore[operator]


def test_header_buffers_accept_up_to_the_cap(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    sink.on_header_field(b"a" * MAX_PART_HEADER_BYTES, 0, MAX_PART_HEADER_BYTES)
    sink.on_header_value(b"a" * MAX_PART_HEADER_BYTES, 0, MAX_PART_HEADER_BYTES)
    sink.on_header_end()


@pytest.mark.parametrize("callback", ["on_header_field", "on_header_value"])
def test_header_buffers_are_capped(tmp_path: Path, callback: str) -> None:
    sink = _sink(tmp_path)
    with pytest.raises(MalformedUpload, match="header"):
        _feed(getattr(sink, callback), MAX_PART_HEADER_BYTES + 1024)
