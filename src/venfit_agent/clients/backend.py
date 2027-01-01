"""Transport boundary for trusted tool adapters. The model never supplies a URL or credentials."""

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from ..harness.state import RunContext, ToolError

# T-25 reports verification=PENDING only after the backend's own 10-second query limit.
TIMEOUT = 15.0
# Backend writes can fail for about 30 seconds while its database fails over.
FINISH_RETRY_DELAYS = (1, 3, 9, 20)
# The backend took the request but did not answer within TIMEOUT.
SlowAnswer = httpx.ReadTimeout


async def send(url, method, path, headers, *, transport=None, payload=None, params=None):
    if not path.startswith("/") or ".." in path or path.startswith("//"):
        raise ValueError("도구 경로를 확인하세요.")
    async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=TIMEOUT) as client:
        r = await client.request(method, url + path, headers=headers, json=payload, params=params)
        if not r.is_success:
            try:
                error = r.json()["error"]
                code, trace_id, details = error["code"], error.get("traceId"), error.get("details")
            except (ValueError, KeyError, TypeError):
                code = trace_id = details = None  # A proxy error has no envelope.
            raise ToolError(r.status_code, code, trace_id, details)
        envelope = r.json()
        if (
            not isinstance(envelope, dict)
            or "data" not in envelope
            # The backend omits meta when there is nothing to report.
            or not isinstance(envelope.get("meta", {}), dict)
        ):
            raise ValueError("도구 응답 형식을 확인하세요.")
        return envelope


@dataclass(frozen=True)
class ToolClient:
    url: str
    token_file: Path
    transport: httpx.AsyncBaseTransport | None = None

    def __post_init__(self):
        uri = urlsplit(self.url)
        if (
            uri.scheme not in {"http", "https"}
            or not uri.hostname
            or uri.username is not None
            or uri.query
            or uri.fragment
            or uri.path != "/tools/v1"
            or uri.port == 18081
        ):
            raise ValueError("도구 API 주소를 확인하세요.")

    @classmethod
    def configured(cls):
        client = cls(
            os.environ["TOOL_API_URL"].rstrip("/"), Path(os.environ["TOOL_API_TOKEN_FILE"])
        )
        client._token()
        return client

    def _token(self) -> str:
        token = self.token_file.read_text(encoding="utf-8").strip()
        if not token or any(c.isspace() for c in token):
            raise ValueError("서비스 토큰이 없습니다.")
        return token

    async def request(
        self,
        scope: RunContext,
        method,
        path,
        *,
        payload=None,
        params=None,
        idempotency_key=None,
        if_match=None,
    ):
        if not scope.stage:
            raise ValueError("실행 범위를 확인하세요.")
        headers = {"Idempotency-Key": str(idempotency_key)} if idempotency_key else {}
        if if_match is not None:
            headers["If-Match"] = str(if_match)
        return await self.call(
            method,
            path,
            agent_id=scope.agent_id,
            run_id=scope.task_run_id,
            pr_id=scope.purchase_request_id,
            line_id=scope.purchase_request_line_id,
            stage=scope.stage,
            headers=headers,
            payload=payload,
            params=params,
        )

    async def call(
        self,
        method,
        path,
        *,
        agent_id,
        run_id,
        pr_id,
        line_id,
        stage,
        headers=None,
        payload=None,
        params=None,
    ):
        """For R-02 runs, which carry no user to build a scope from."""
        headers = {
            "Authorization": "Bearer " + self._token(),
            "X-Agent-Id": agent_id,
            "X-Run-Id": run_id,
            "X-Stage": stage,
        } | (headers or {})
        if pr_id:
            headers["X-Pr-Id"] = pr_id
        if line_id:
            headers["X-Pr-Line-Id"] = line_id
        return await send(
            self.url,
            method,
            path,
            headers,
            transport=self.transport,
            payload=payload,
            params=params,
        )

    async def save(self, scope: RunContext, path, payload, *, idempotency_key=None):
        """POST, sent again after a lost answer. Only for tools that take a repeat as the same."""
        for delay in (*FINISH_RETRY_DELAYS, None):
            try:
                return await self.request(
                    scope, "POST", path, payload=payload, idempotency_key=idempotency_key
                )
            except Exception as exc:
                if delay is None or (isinstance(exc, ToolError) and exc.status < 500):
                    raise
            await asyncio.sleep(delay)

    async def finish(self, *, agent_id, run_id, pr_id, line_id, stage, status, reason=None):
        """T-34. Retried because a lost report leaves the run RUNNING in the backend."""
        for delay in (*FINISH_RETRY_DELAYS, None):
            try:
                await self.call(
                    "POST",
                    f"/runs/{run_id}/finish",
                    agent_id=agent_id,
                    run_id=run_id,
                    pr_id=pr_id,
                    line_id=line_id,
                    stage=stage,
                    payload={"status": status, "reason": reason},
                )
                return
            except (ToolError, httpx.TransportError) as exc:
                if delay is None or (isinstance(exc, ToolError) and exc.status < 500):
                    raise
            await asyncio.sleep(delay)
