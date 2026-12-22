"""Streaming of one multipart file field to disk, with a hard size limit.

Starlette's own form parsing spools the whole body before the handler runs, so a client could
fill the disk before any limit is checked. This module parses the request stream as it
arrives and stops as soon as the file (or the body as a whole) goes past its limit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from python_multipart.exceptions import FormParserError
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.requests import Request

from futbol_eye.api.validation import InputRejected, PayloadTooLarge, UnsupportedMediaType

FILE_FIELD = "file"
MULTIPART_MEDIA_TYPE = "multipart/form-data"
# Boundaries, part headers and small form fields around the file: the body may exceed the
# file limit by at most this much before it is cut off.
MULTIPART_OVERHEAD_BYTES = 64 * 1024
# Longest part header name, and longest value, kept in memory while parsing.
MAX_PART_HEADER_BYTES = 8 * 1024


class MalformedUpload(InputRejected):
    status = 422
    title = "Malformed upload"


class MissingFile(InputRejected):
    status = 422
    title = "Missing file"


@dataclass(frozen=True)
class ReceivedUpload:
    """The file stored on disk and what the client declared about it."""

    content_type: str
    size_bytes: int


def _append_capped(buffer: bytearray, data: bytes) -> None:
    """Append `data` to a part header buffer, refusing headers past the cap."""
    if len(buffer) + len(data) > MAX_PART_HEADER_BYTES:
        raise MalformedUpload(f"A part header is longer than {MAX_PART_HEADER_BYTES} bytes.")
    buffer += data


class _FileSink:
    """Parser callbacks writing the `file` part to `dest`."""

    def __init__(self, dest: Path, limit_bytes: int) -> None:
        self._dest = dest
        self._limit = limit_bytes
        self._body_limit = limit_bytes + MULTIPART_OVERHEAD_BYTES
        self._body_bytes = 0
        self._field = bytearray()
        self._value = bytearray()
        self._headers: dict[str, str] = {}
        self._out: BinaryIO | None = None
        self._done = False
        self.size_bytes = 0
        self.content_type = ""
        self.found = False
        self.ended = False

    def count_body(self, n: int) -> None:
        self._body_bytes += n
        if self._body_bytes > self._body_limit:
            raise PayloadTooLarge(f"The request body exceeds the {self._limit} byte file limit.")

    def on_part_begin(self) -> None:
        self._headers = {}

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        _append_capped(self._field, data[start:end])

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        _append_capped(self._value, data[start:end])

    def on_header_end(self) -> None:
        name = self._field.decode("latin-1").lower()
        self._headers[name] = self._value.decode("latin-1")
        self._field.clear()
        self._value.clear()

    def on_headers_finished(self) -> None:
        _, params = parse_options_header(self._headers.get("content-disposition", ""))
        is_file_field = params.get(b"name", b"").decode("utf-8", "replace") == FILE_FIELD
        if is_file_field and not self._done:
            self._out = self._dest.open("wb")
            self.content_type = self._headers.get("content-type", "")
            self.found = True

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._out is None:
            return
        self.size_bytes += end - start
        if self.size_bytes > self._limit:
            raise PayloadTooLarge(f"The upload exceeds the limit of {self._limit} bytes.")
        self._out.write(data[start:end])

    def on_part_end(self) -> None:
        self.close()
        if self.found:
            self._done = True

    def on_end(self) -> None:
        self.ended = True

    def close(self) -> None:
        if self._out is not None:
            self._out.close()
            self._out = None


async def receive_upload(request: Request, dest: Path, limit_bytes: int) -> ReceivedUpload:
    """Stream the `file` field of a multipart request to `dest`.

    Raises `InputRejected` subclasses; on any error `dest` may hold a partial file, which the
    caller removes together with the job directory.
    """
    media_type, params = parse_options_header(request.headers.get("content-type", ""))
    if media_type.decode("latin-1").lower() != MULTIPART_MEDIA_TYPE:
        raise UnsupportedMediaType(f"Send the video as {MULTIPART_MEDIA_TYPE}.")
    boundary = params.get(b"boundary")
    if not boundary:
        raise MalformedUpload("The multipart boundary is missing.")
    sink = _FileSink(dest, limit_bytes)
    try:
        parser = MultipartParser(
            boundary,
            {
                "on_part_begin": sink.on_part_begin,
                "on_header_field": sink.on_header_field,
                "on_header_value": sink.on_header_value,
                "on_header_end": sink.on_header_end,
                "on_headers_finished": sink.on_headers_finished,
                "on_part_data": sink.on_part_data,
                "on_part_end": sink.on_part_end,
                "on_end": sink.on_end,
            },
        )
        async for chunk in request.stream():
            sink.count_body(len(chunk))
            parser.write(chunk)
        parser.finalize()
    except FormParserError as exc:
        raise MalformedUpload(f"The multipart body could not be parsed: {exc}") from exc
    finally:
        sink.close()
    if not sink.ended:
        raise MalformedUpload("The multipart body ends before its closing boundary.")
    if not sink.found:
        raise MissingFile(f"The multipart body has no '{FILE_FIELD}' field.")
    return ReceivedUpload(sink.content_type, sink.size_bytes)
