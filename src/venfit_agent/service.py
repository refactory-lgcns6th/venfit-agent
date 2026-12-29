"""Shared by the run APIs R-01~R-03: backend caller verification and error envelope."""

import logging
import os
import re
from functools import lru_cache
from typing import Annotated
from uuid import uuid4

import jwt
from fastapi import Depends, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from .log import current_trace

logger = logging.getLogger(__name__)
Bearer = Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]


class TraceMiddleware:
    """백엔드가 준 X-Trace-Id를 응답과 로그에 잇는다. 없거나 형식이 다르면 새로 만든다."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            given = Headers(scope=scope).get("x-trace-id", "")
            current_trace.set(given if re.fullmatch("[0-9a-f]{32}", given) else uuid4().hex)
        await self.app(scope, receive, send)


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
        self.trace_id = current_trace.get()


@lru_cache
def _key_client(issuer: str) -> jwt.PyJWKClient:
    # The backend stops waiting for R-02 after 8 seconds; the library default is 30.
    return jwt.PyJWKClient(f"{issuer}/keys", timeout=3)


def _reject(status: int, reason: str) -> ApiError:
    if status == 401:
        error = ApiError(401, "AUTH_REQUIRED", "서비스 인증이 필요합니다.")
    else:
        error = ApiError(503, "POLICY_UNAVAILABLE", "서비스 인증을 확인할 수 없습니다.")
    # Log the reason name only: library messages can quote parts of the token.
    logger.warning("서비스 토큰 확인 실패: %s", reason, extra={"trace_id": error.trace_id})
    return error


# Not async: the key download blocks, so FastAPI must run this in a worker thread.
def verify_caller(credentials: Bearer) -> None:
    """Accept only the backend's service account token. Wrong token 401, cannot verify 503."""
    if not credentials:
        raise _reject(401, "토큰 없음")
    issuer = os.getenv("CALLER_TOKEN_ISSUER")
    audience = os.getenv("CALLER_TOKEN_AUDIENCE")
    subject = os.getenv("CALLER_ALLOWED_SUBJECT")
    if not (issuer and audience and subject):
        raise _reject(503, "설정 누락")
    token = credentials.credentials
    try:
        kid = jwt.get_unverified_header(token).get("kid")
        try:
            # An unknown kid and a broken key response raise the same error, so load keys first.
            keys = _key_client(issuer)
            key = keys.match_kid(keys.get_signing_keys(), kid)
        except (jwt.PyJWTError, OSError, ValueError) as exc:
            raise _reject(503, type(exc).__name__) from None
        # get_signing_key locks while it downloads, so a cached key must not go through it.
        key = key or keys.get_signing_key(kid)
        jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            issuer=issuer,
            audience=audience,
            subject=subject,
            # nbf is the issue time, so a slightly slow node clock would refuse a fresh token.
            leeway=30,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
    except (jwt.PyJWKClientConnectionError, jwt.PyJWKSetError, OSError, ValueError) as exc:
        raise _reject(503, type(exc).__name__) from None
    except jwt.PyJWTError as exc:
        raise _reject(401, type(exc).__name__) from None


def install_errors(app: FastAPI) -> None:
    app.add_middleware(TraceMiddleware)

    @app.exception_handler(ApiError)
    async def api_error(request: Request, error: ApiError):
        detail = ErrorDetail(
            code=error.code, message=error.message, details=[], traceId=error.trace_id
        )
        return JSONResponse(
            ErrorResponse(error=detail).model_dump(by_alias=True),
            status_code=error.status,
            headers={"X-Trace-Id": error.trace_id},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        if not request.url.path.startswith("/agent/v1/"):
            return await request_validation_exception_handler(request, error)
        # Do not echo raw prompts, credentials or unknown fields to the caller.
        return await api_error(
            request, ApiError(422, "VALIDATION_FAILED", "요청 입력을 확인해 주세요.")
        )
