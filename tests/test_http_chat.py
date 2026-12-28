import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.chat import ChatTurn
from venfit_agent.clients.backend import ToolClient, ToolError
from venfit_agent.harness import RunContext

from .fakes.chat import FixedChatModel
from .fakes.http_tools import HttpTools
from .fakes.tools.server import create_app
from .local_chat import mock_execution


def ask(api, question, model=None):
    turn = ChatTurn(
        taskRunId="test", conversationId="c", turnId="t", channel="BUYER", text=question
    )
    return asyncio.run(mock_execution(turn, model, backend=api).run(question))


@pytest.mark.parametrize(
    ("question", "tool", "answer"),
    [
        ("오늘 할 일 보여줘", "T-06", "승인"),
        ("10번 품목 기록 보여줘", "T-26", "밸브"),
        ("10번 품목 상태", "T-05", "밸브"),
        ("10번 품목 거래 실적", "T-08", "1건"),
        ("10번 품목 업체 인증", "T-09", "ISO"),
        ("지난 대화 보여줘", "T-23", "PR-0001"),
        ("10번 품목 저장된 추천", "T-28", "가온정밀"),
    ],
)
def test_http_tools_and_harness(tmp_path, question, tool, answer):
    backend = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite")))
    result = ask(backend, question)
    assert result.status == "DONE" and answer in result.answer
    assert [c.name for c in result.calls] == ["model", tool, "model"]
    assert [a.tool_id for a in result.artifacts] == [tool]
    if tool == "T-26":
        assert "볼트" not in result.answer


def test_runtime_rechecks_authorization_and_no_fallback_to_static_json(tmp_path):
    transport = httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite"))
    for scenario in ("revoked", "unavailable"):
        result = ask(HttpTools(transport=transport, scenario=scenario), "오늘 할 일")
        assert result.status != "DONE" and not result.artifacts and not result.answer
    api = HttpTools(transport=transport, scenario="empty")
    assert "없습니다" in ask(api, "오늘 할 일").answer
    assert ask(api, "10번 품목 추천해줘").status == "DONE"
    assert ask(api, "10번 품목 추천해줘").status == "DONE"
    assert ask(api, "10번 품목 추천해줘").status == "DONE"
    assert ask(api, "10번 품목 추천해줘").reason == "METADATA_NOT_RESERVED"


def test_summary_failure_keeps_verified_briefing_only(tmp_path):
    def once(messages):
        if len(messages) > 2:
            raise TimeoutError
        return AIMessage(content="", tool_calls=[{"name": "T-06", "args": {}, "id": "a"}])

    api = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "test.sqlite")))
    result = ask(api, "오늘 할 일", FixedChatModel(reply=once))
    assert result.reason == "MODEL_ERROR" and result.artifacts[0].data["groups"]["DUE_TODAY"]


def test_never_send_demo_credentials_to_other_services():
    for url in [
        "http://other-host:18081/tools/v1",
        "http://127.0.0.1:8081/tools/v1",
        "http://127.0.0.1:18081@evil.invalid/tools/v1",
    ]:
        with pytest.raises(ValueError):
            HttpTools(url)


SCOPE = RunContext(
    tenant_id="demo",
    actor_id="owner",
    stage="DEMO",
    agent_id="buyer",
    task_run_id="r1",
    trace_id="trace",
    purchase_request_id="pr-demo",
    conversation_id="c",
    turn_id="t",
    channel="BUYER",
)


def real_client(tmp_path, handler):
    token = tmp_path / "token"
    token.write_text("token")
    return ToolClient("http://backend:8081/tools/v1", token, httpx.MockTransport(handler))


def test_real_client_rereads_rotated_service_token_and_preserves_scope(tmp_path):
    seen = []

    def capture(request):
        seen.append(
            (request.url.path, request.headers["Authorization"], request.headers["X-Run-Id"])
        )
        return httpx.Response(200, json={"data": [], "meta": {}})

    client = real_client(tmp_path, capture)
    for value in ("first", "second"):
        client.token_file.write_text(value)
        asyncio.run(client.request(SCOPE, "GET", "/briefing"))
    assert seen == [("/tools/v1/briefing", "Bearer " + v, "r1") for v in ["first", "second"]]


def test_real_client_waits_longer_than_the_backend_graph_query_limit(tmp_path):
    seen = []

    def pending(request):
        seen.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"data": {"verification": "PENDING"}, "meta": {}})

    result = asyncio.run(real_client(tmp_path, pending).request(SCOPE, "POST", "/graph/query"))
    assert result["data"]["verification"] == "PENDING" and seen[0] > 10


@pytest.mark.parametrize(
    ("status", "body", "code", "trace"),
    [
        (
            429,
            {"json": {"error": {"code": "METADATA_LIMIT_REACHED", "traceId": "t1"}}},
            "METADATA_LIMIT_REACHED",
            "t1",
        ),
        (
            429,
            {"json": {"error": {"code": "USAGE_LIMIT_REACHED", "traceId": "t2"}}},
            "USAGE_LIMIT_REACHED",
            "t2",
        ),
        (502, {"text": "<html>Bad Gateway</html>"}, None, None),
        (503, {"json": {"error": "down"}}, None, None),
    ],
)
def test_real_client_keeps_error_code_and_trace(tmp_path, status, body, code, trace):
    client = real_client(tmp_path, lambda request: httpx.Response(status, **body))
    with pytest.raises(ToolError) as caught:
        asyncio.run(client.request(SCOPE, "POST", "/metadata/collect"))
    assert (caught.value.status, caught.value.code, caught.value.trace_id) == (status, code, trace)


def test_real_client_accepts_the_backend_envelope_without_meta(tmp_path):
    client = real_client(tmp_path, lambda request: httpx.Response(200, json={"data": {"id": 1}}))
    assert asyncio.run(client.request(SCOPE, "GET", "/briefing")) == {"data": {"id": 1}}


@pytest.mark.parametrize("body", [{"meta": {}}, {"data": 1, "meta": []}, []])
def test_real_client_rejects_an_unknown_envelope(tmp_path, body):
    client = real_client(tmp_path, lambda request: httpx.Response(200, json=body))
    with pytest.raises(ValueError):
        asyncio.run(client.request(SCOPE, "GET", "/briefing"))


CALL = {
    "agent_id": "quotation",
    "run_id": "r1",
    "pr_id": "pr-1",
    "line_id": "line-1",
    "stage": "COMPARE",
}


def test_run_call_sends_the_five_common_headers(tmp_path):
    seen = []

    def capture(request):
        seen.append({k: v for k, v in request.headers.items() if k.startswith("x-")})
        return httpx.Response(200, json={"data": {}})

    asyncio.run(real_client(tmp_path, capture).call("POST", "/comparisons", **CALL, payload={}))
    ids = {"x-agent-id": "quotation", "x-run-id": "r1", "x-pr-id": "pr-1", "x-pr-line-id": "line-1"}
    assert seen == [ids | {"x-stage": "COMPARE"}]


@pytest.mark.parametrize(
    ("answers", "calls", "delivered"),
    [
        ([503, 200], 2, True),
        ([httpx.ReadTimeout("late"), 502, 200], 3, True),
        ([503, 503, 503], 3, False),
        ([403], 1, False),
    ],
)
def test_finish_retries_only_transient_failures(tmp_path, monkeypatch, answers, calls, delivered):
    monkeypatch.setattr("venfit_agent.clients.backend.FINISH_RETRY_DELAYS", (0, 0))
    seen, left = [], list(answers)

    def answer(request):
        seen.append((request.url.path, json.loads(request.content)))
        if isinstance(result := left.pop(0), Exception):
            raise result
        return httpx.Response(result, json={"data": {}})

    finish = real_client(tmp_path, answer).finish(**CALL, status="FAILED", reason="NO_VALID_QUOTE")
    if delivered:
        asyncio.run(finish)
    else:
        with pytest.raises(ToolError):
            asyncio.run(finish)
    body = {"status": "FAILED", "reason": "NO_VALID_QUOTE"}
    assert seen == [("/tools/v1/runs/r1/finish", body)] * calls


@pytest.mark.parametrize(
    ("url", "token"),
    [("", "token"), ("http://backend:8081", "token"), ("http://backend:8081/tools/v1", " ")],
)
def test_configured_client_rejects_unusable_settings(tmp_path, monkeypatch, url, token):
    (tmp_path / "token").write_text(token)
    monkeypatch.setenv("TOOL_API_URL", url)
    monkeypatch.setenv("TOOL_API_TOKEN_FILE", str(tmp_path / "token"))
    with pytest.raises(ValueError):
        ToolClient.configured()


def test_budget_exhaustion_blocks_tool_dispatch(tmp_path):
    backend = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite")))
    asyncio.run(
        backend.request(
            "POST",
            "/runs/chat-demo/usage",
            dict(
                status="STARTED",
                agent="buyer",
                judgmentName="chat",
                modelId="stub",
                estimatedCostUsd=10,
            ),
        )
    )
    result = ask(backend, "오늘 할 일")
    assert result.reason == "USAGE_LIMIT_REACHED" and not result.artifacts


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("USAGE_LIMIT_REACHED", "USAGE_LIMIT_REACHED"),
        ("METADATA_LIMIT_REACHED", "METADATA_NOT_RESERVED"),
        ("OTHER", "TOOL_ERROR"),
    ],
)
def test_metadata_reservation_distinguishes_429_codes(tmp_path, code, reason):
    app = httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite"))

    async def reject_collect(request):
        if request.url.path.endswith("/metadata/collect"):
            return httpx.Response(429, json={"error": {"code": code, "traceId": "t"}})
        return await app.handle_async_request(request)

    backend = HttpTools(transport=httpx.MockTransport(reject_collect))
    assert ask(backend, "10번 품목 추천해줘").reason == reason


def test_offline_fixture_stays_offline_with_product_env(monkeypatch):
    monkeypatch.setenv("TOOL_API_URL", "http://backend:8081/tools/v1")
    assert ask(None, "오늘 할 일").status == "DONE"
