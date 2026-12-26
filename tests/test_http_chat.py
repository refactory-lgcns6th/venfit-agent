import asyncio

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.chat import ChatTurn
from venfit_agent.clients.backend import ToolClient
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


def test_real_client_rereads_rotated_service_token_and_preserves_scope(tmp_path):
    token = tmp_path / "token"
    seen = []

    def capture(request):
        seen.append(
            (request.url.path, request.headers["Authorization"], request.headers["X-Run-Id"])
        )
        return httpx.Response(200, json={"data": [], "meta": {}})

    client = ToolClient(
        "http://backend:8081/tools/v1", token, transport=httpx.MockTransport(capture)
    )
    scope = RunContext(
        tenant_id="demo",
        actor_id="owner",
        stage="DEMO",
        agent_id="buyer",
        task_run_id="r1",
        purchase_request_id="pr-demo",
        conversation_id="c",
        turn_id="t",
        channel="BUYER",
    )
    for value in ("first", "second"):
        token.write_text(value)
        asyncio.run(client.request(scope, "GET", "/briefing"))
    assert seen == [("/tools/v1/briefing", "Bearer " + v, "r1") for v in ["first", "second"]]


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


def test_offline_fixture_stays_offline_with_product_env(monkeypatch):
    monkeypatch.setenv("TOOL_API_URL", "http://backend:8081/tools/v1")
    assert ask(None, "오늘 할 일").status == "DONE"
