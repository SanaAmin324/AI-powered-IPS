"""Common error format and exception handlers for the AI-IPS API (Day 12).

Every error response has the same shape:

    {"error": {"code": "<machine-readable code>", "message": "<text>", "details": <optional>}}

Messages never contain stack traces, raw exception text from internal
components, or filesystem paths. Full details are written to the server log.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("aiips.api")

# Error codes used by the API (later stages add their own uses of these)
INVALID_REQUEST = "invalid_request"
INVALID_FEATURES = "invalid_features"      # stage 12.2: features rejected by the prediction engine
BATCH_TOO_LARGE = "batch_too_large"        # stage 12.2: more records than the configured limit
RUN_NOT_FOUND = "run_not_found"            # stage 12.3: unknown or evicted run_id
ALREADY_LOGGED = "already_logged"          # stage 12.3: duplicate POST /events/log
EVENT_STORE_UNAVAILABLE = "event_store_unavailable"  # stage 12.3: SQLite write failed (retryable)
MODEL_UNAVAILABLE = "model_unavailable"
NOT_FOUND = "not_found"
METHOD_NOT_ALLOWED = "method_not_allowed"
INTERNAL_ERROR = "internal_error"
HTTP_ERROR = "http_error"


class ApiError(Exception):
    """An error the API reports deliberately, with a status code and error code."""

    def __init__(self, status_code, code, message, details=None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


def error_body(code, message, details=None):
    return {"error": {"code": code, "message": message, "details": details}}


def model_unavailable():
    return ApiError(503, MODEL_UNAVAILABLE,
                    "The model is not loaded (see GET /health). Model-dependent endpoints are unavailable.")


def _validation_details(errors):
    """Field locations and messages only - submitted values are not echoed back."""
    return [{"location": [str(part) for part in error.get("loc", ())],
             "message": error.get("msg", ""), "type": error.get("type", "")} for error in errors]


async def _api_error_handler(request: Request, error: ApiError):
    return JSONResponse(status_code=error.status_code,
                        content=error_body(error.code, error.message, error.details))


async def _validation_error_handler(request: Request, error: RequestValidationError):
    return JSONResponse(status_code=422, content=error_body(
        INVALID_REQUEST, "The request does not match the expected schema.",
        _validation_details(error.errors())))


async def _http_error_handler(request: Request, error: StarletteHTTPException):
    codes = {404: NOT_FOUND, 405: METHOD_NOT_ALLOWED}
    messages = {404: "No such endpoint.", 405: "This method is not allowed for this endpoint."}
    message = messages.get(error.status_code, "The request could not be processed.")
    return JSONResponse(status_code=error.status_code, headers=getattr(error, "headers", None),
                        content=error_body(codes.get(error.status_code, HTTP_ERROR), message))


async def _unexpected_error_handler(request: Request, error: Exception):
    logger.exception("Unexpected error while handling %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content=error_body(
        INTERNAL_ERROR, "An unexpected internal error occurred. See the server log for details."))


def install_error_handlers(app: FastAPI):
    app.add_exception_handler(ApiError, _api_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, _http_error_handler)
    app.add_exception_handler(Exception, _unexpected_error_handler)
