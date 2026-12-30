"""One error format for every failure: {"error": {"code", "message", "details"}}."""

from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

# Python renamed these statuses in 3.13. Fix the names so the API codes never change.
STABLE_CODES = {413: "content_too_large", 422: "unprocessable_content"}


def error_response(
    status: int, message: str, details: Any = None, headers: dict[str, str] | None = None
) -> JSONResponse:
    code = STABLE_CODES.get(status) or HTTPStatus(status).name.lower()
    body = {"error": {"code": code, "message": message, "details": details}}
    return JSONResponse(body, status_code=status, headers=headers)


async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
    return error_response(exc.status_code, str(exc.detail), headers=exc.headers)


async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Leave out the rejected input: it may be private or very large.
    details = [{"field": list(e["loc"]), "message": e["msg"]} for e in exc.errors()]
    return error_response(422, "The request is not valid.", details)


async def _unexpected_error(_: Request, __: Exception) -> JSONResponse:
    # Starlette logs the traceback; the client gets no internal details.
    return error_response(500, "An unexpected error occurred.")


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(Exception, _unexpected_error)
