"""RFC 9457 problem responses: every error body of the API goes through here."""

from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from futbol_eye.api.validation import InputRejected

PROBLEM_MEDIA_TYPE = "application/problem+json"
PROBLEM_TYPE = "about:blank"
INTERNAL_ERROR_DETAIL = "The server failed to process the request."

_log = structlog.get_logger(__name__)


def problem_response(
    status: int, title: str, detail: str, headers: Mapping[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        {"type": PROBLEM_TYPE, "title": title, "status": status, "detail": detail},
        status_code=status,
        media_type=PROBLEM_MEDIA_TYPE,
        headers=headers,
    )


def _title(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Error"


def _input_rejected(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, InputRejected)
    return problem_response(exc.status, exc.title, exc.detail)


def _http_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    detail = exc.detail if exc.detail else _title(exc.status_code)
    return problem_response(exc.status_code, _title(exc.status_code), detail, exc.headers)


def _invalid_request(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    parts = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
    return problem_response(422, _title(422), "; ".join(parts) or "Invalid request.")


def _unexpected(request: Request, exc: Exception) -> JSONResponse:
    _log.error("unhandled_error", path=request.url.path, exc_info=exc)
    return problem_response(500, _title(500), INTERNAL_ERROR_DETAIL)


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(InputRejected, _input_rejected)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(Exception, _unexpected)
