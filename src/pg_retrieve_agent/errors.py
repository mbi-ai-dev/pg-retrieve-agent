"""Errors in the form of OpenAI's API: `{"error": {message, type, param, code}}`."""

from __future__ import annotations

import logging
from typing import Any

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

log = logging.getLogger("pg_retrieve_agent.errors")

RETRY_S = 5


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.param = param
        self.headers = headers


def invalid(message: str, param: str | None = None, code: str = "invalid_value") -> ApiError:
    return ApiError(400, code, message, param=param)


def not_found(what: str) -> ApiError:
    return ApiError(404, "not_found", f"{what} not found")


_TYPES = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}


def body(status: int, code: str, message: str, param: str | None = None) -> dict[str, Any]:
    kind = _TYPES.get(status, "server_error" if status >= 500 else "invalid_request_error")
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}


def install(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        content = body(exc.status, exc.code, exc.message, exc.param)
        return JSONResponse(content, exc.status, headers=exc.headers)

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "error")
        content = body(exc.status_code, code, str(exc.detail))
        return JSONResponse(content, exc.status_code, headers=exc.headers)

    @app.exception_handler(psycopg.OperationalError)  # that of the pool is one, too
    @app.exception_handler(psycopg.InterfaceError)
    async def no_database(_: Request, exc: Exception) -> JSONResponse:
        log.warning("database not available", extra={"error": type(exc).__name__})
        content = body(503, "database_unavailable", "the service is not available for a moment")
        return JSONResponse(content, 503, headers={"Retry-After": str(RETRY_S)})

    @app.exception_handler(psycopg.DataError)
    async def bad_value(_: Request, exc: Exception) -> JSONResponse:
        """A value in the request that PostgreSQL refuses, such as an id with a NUL."""
        return JSONResponse(body(400, "invalid_value", "the request has an invalid value"), 400)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        """The web server logs it."""
        return JSONResponse(body(500, "server_error", "an unexpected error"), 500)
