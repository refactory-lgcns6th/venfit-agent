"""Transport boundary for trusted tool adapters. The model never supplies a URL or credentials."""

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from ..harness.state import RunContext

# T-25 reports verification=PENDING only after the backend's own 10-second query limit.
TIMEOUT = 15.0


class ToolError(Exception):
    """Backend failure. Callers branch on code because one HTTP status covers several cases."""

    def __init__(self, status, code=None, trace_id=None):
        super().__init__(f"{status} {code}")
        self.status = status
        self.code = code
        self.trace_id = trace_id


async def send(url, method, path, headers, *, transport=None, payload=None, params=None):
    if not path.startswith("/") or ".." in path or path.startswith("//"):
        raise ValueError("도구 경로를 확인하세요.")
    async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=TIMEOUT) as client:
        r = await client.request(method, url + path, headers=headers, json=payload, params=params)
        if not r.is_success:
            try:
                error = r.json()["error"]
                code, trace_id = error["code"], error.get("traceId")
            except (ValueError, KeyError, TypeError):
                code = trace_id = None  # A proxy error has no envelope.
            raise ToolError(r.status_code, code, trace_id)
        envelope = r.json()
        if (
            not isinstance(envelope, dict)
            or "data" not in envelope
            or not isinstance(envelope.get("meta"), dict)
        ):
            raise ValueError("도구 응답 형식을 확인하세요.")
        return envelope


@dataclass(frozen=True)
class ToolClient:
    url: str
    token_file: Path
    transport: httpx.AsyncBaseTransport | None = None

    @classmethod
    def configured(cls):
        return cls(os.environ["TOOL_API_URL"].rstrip("/"), Path(os.environ["TOOL_API_TOKEN_FILE"]))

    async def request(
        self, scope: RunContext, method, path, *, payload=None, params=None, idempotency_key=None
    ):
        uri = urlsplit(self.url)
        if (
            uri.scheme not in {"http", "https"}
            or not uri.hostname
            or uri.username is not None
            or uri.query
            or uri.fragment
            or uri.path != "/tools/v1"
            or uri.port == 18081
            or not scope.stage
        ):
            raise ValueError("도구 API 주소와 실행 범위를 확인하세요.")
        token = self.token_file.read_text(encoding="utf-8").strip()
        if not token or any(c.isspace() for c in token):
            raise ValueError("서비스 토큰이 없습니다.")
        headers = {
            "Authorization": "Bearer " + token,
            "X-Agent-Id": scope.agent_id,
            "X-Stage": scope.stage,
            "X-Run-Id": scope.task_run_id,
        }
        if scope.purchase_request_id:
            headers["X-Pr-Id"] = scope.purchase_request_id
        if scope.purchase_request_line_id:
            headers["X-Pr-Line-Id"] = scope.purchase_request_line_id
        if idempotency_key:
            headers["Idempotency-Key"] = str(idempotency_key)
        return await send(
            self.url,
            method,
            path,
            headers,
            transport=self.transport,
            payload=payload,
            params=params,
        )
