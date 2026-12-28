"""Shared by the run APIs R-01~R-03: error envelope."""

from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

Bearer = Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: list[object]
    trace_id: str = Field(alias="traceId")


class ErrorResponse(BaseModel):
    error: ErrorDetail


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        self.message = message


def install_errors(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(request: Request, error: ApiError):
        trace_id = uuid4().hex
        body = ErrorResponse(
            error=ErrorDetail(code=error.code, message=error.message, details=[], traceId=trace_id)
        )
        return JSONResponse(
            body.model_dump(by_alias=True),
            status_code=error.status,
            headers={"X-Trace-Id": trace_id},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        if not request.url.path.startswith("/agent/v1/"):
            return await request_validation_exception_handler(request, error)
        # Do not echo raw prompts, credentials or unknown fields to the caller.
        return await api_error(
            request, ApiError(422, "VALIDATION_FAILED", "요청 입력을 확인해 주세요.")
        )
