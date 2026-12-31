"""요청자의 실제 조회 도구. 백엔드로 나가는 요청과 받은 값이 답변까지 이어지는지 확인한다."""

import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import ExecutionHarness
from venfit_agent.harness.permissions import role_permissions
from venfit_agent.orchestration import AgentGraph
from venfit_agent.requester import run_intent
from venfit_agent.tools.lookup import requester_tools

from .fakes.chat import FixedChatModel
from .test_orchestration import context

DRAFT = "11111111-1111-4111-8111-111111111111"
FOUND = {
    "status": {
        "purchaseRequestId": "33333333-3333-4333-8333-333333333333",
        "erpPrNo": "PR-0003",
        "stage": "RFQ",
        "lines": [{"lineNo": 10, "itemName": "너트", "stage": "RFQ", "onHold": False}],
        "asOf": "2026-12-31T00:00:00Z",
    }
}


@pytest.fixture
def ask(tmp_path):
    """도구를 한 번 부르고 받은 자료를 그대로 답하는 모델로 상태를 묻고 (결과, 백엔드가 받은 요청)을 돌려준다."""
    (tmp_path / "token").write_text("tool-token")

    def send(args, status=200, body=None, **scope):
        seen = []

        def backend(request):
            seen.append(request)
            return httpx.Response(status, json=body or {"data": FOUND})

        def reply(messages):
            if messages[-1].type == "tool":
                return AIMessage(messages[-1].text)
            return AIMessage("", tool_calls=[{"name": "T-05", "args": args, "id": "c1"}])

        client = ToolClient(
            "http://backend:8081/tools/v1", tmp_path / "token", httpx.MockTransport(backend)
        )
        harness = ExecutionHarness(
            FixedChatModel(reply=reply),
            requester_tools(client),
            lookup_permissions=role_permissions,
        )
        run = context("requester", None).model_copy(
            update={"stage": "CHAT", "purchase_request_id": DRAFT} | scope
        )
        [result] = asyncio.run(run_intent(AgentGraph(harness), run, "너트 건 어때?", "STATUS"))
        return result, seen

    return send


@pytest.mark.parametrize(
    ("args", "query"),
    [
        ({"item_name": "너트"}, {"itemName": "너트"}),
        ({"erp_pr_no": "PR-0003", "item_name": ""}, {"erpPrNo": "PR-0003"}),
    ],
)
def test_status_searches_from_the_linked_draft(ask, args, query):
    result, [request] = ask(args)
    assert (request.method, request.url.path) == (
        "GET",
        f"/tools/v1/purchase-requests/{DRAFT}/status",
    )
    # 다른 요청을 찾을 때도 경로와 헤더는 연결된 초안 그대로다.
    assert dict(request.url.params) == query and request.headers["X-Pr-Id"] == DRAFT
    assert request.headers["X-Agent-Id"] == "requester"
    assert request.headers["X-Run-Id"] == result.scope.task_run_id
    assert request.headers["Authorization"] == "Bearer tool-token"
    label, _, data = result.answer.partition("\n")
    assert (label, json.loads(data)) == ("[PR-0003]", FOUND)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (403, ("STOPPED", "PERMISSION_DENIED")),
        (404, ("STOPPED", "PERMISSION_DENIED")),
        (429, ("FAILED", "TOOL_ERROR")),
        (503, ("FAILED", "TOOL_ERROR")),
    ],
)
def test_refused_or_failed_lookup_is_not_answered(ask, status, expected):
    result, _ = ask({"item_name": "너트"}, status, {"error": {"code": "ANY", "traceId": "t"}})
    assert (result.status, result.reason) == expected and result.answer is None


def test_chat_without_a_linked_request_calls_nothing(ask):
    result, seen = ask({"item_name": "너트"}, purchase_request_id=None)
    assert (result.reason, seen) == ("TOOL_ERROR", [])
