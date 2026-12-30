import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from venfit_agent.chat import ChatTurn, resolve_chat
from venfit_agent.harness import ExecutionHarness
from venfit_agent.main import app
from venfit_agent.orchestration import AgentGraph

from . import local_chat
from .fakes.backend import FakeBackend
from .fakes.chat import FixedChatModel

PATH = "/agent/v1/chat"
TRACE = "0123456789abcdef" * 2
HEADERS = {"Authorization": "Bearer local-mock"}
TURN = {
    "taskRunId": "run-03",
    "conversationId": "conversation-01",
    "turnId": "turn-02",
    "channel": "BUYER",
    "text": "오늘 할 일 보여줘",
}


DRAFT = {"channel": "REQUESTER", "purchaseRequestId": "pr-demo", "draftVersionNo": 1}
LINE = {"purchaseRequestId": "pr-demo", "purchaseRequestLineId": "line-10"}


def events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-trace-id"]
    assert "no-store" in response.headers["cache-control"]
    assert response.text.endswith("\n\n")
    frames = []
    for frame in response.text.rstrip().split("\n\n"):
        event, data = frame.splitlines()
        assert event.startswith("event: ") and data.startswith("data: ")
        frames.append((event[7:], json.loads(data[6:])))
    assert [name for name, _ in frames] == [
        "turn.started",
        "intent",
        "message.delta",
        "turn.completed",
    ]
    assert frames[0][1] == {"turnId": TURN["turnId"]}
    assert frames[-1][1] == {}
    return frames[1][1], frames[2][1]["text"]


@pytest.fixture
def backend(monkeypatch):
    backend = FakeBackend()
    monkeypatch.setattr(local_chat, "FakeBackend", lambda: backend)
    monkeypatch.setitem(app.dependency_overrides, resolve_chat, local_chat.resolve_mock_chat)
    return backend


def test_service_fails_closed_without_caller_settings(monkeypatch):
    for name in ("CALLER_TOKEN_ISSUER", "CALLER_TOKEN_AUDIENCE", "CALLER_ALLOWED_SUBJECT"):
        monkeypatch.delenv(name, raising=False)
    with TestClient(app) as client:
        assert client.post(PATH, json=TURN).status_code == 401
        assert client.post(PATH, json=TURN, headers=HEADERS).status_code == 503
        operation = client.get("/openapi.json").json()["paths"][PATH]["post"]
        assert "text/event-stream" in operation["responses"]["200"]["content"]
        assert operation["security"]


@pytest.mark.parametrize("partial", [True, False])
def test_r01_briefing_calls_one_tool_and_keeps_ids(backend, partial):
    if not partial:
        backend.briefing_fixture = "briefing_complete.json"
    with TestClient(app) as client:
        response = client.post(PATH, headers=HEADERS | {"X-Trace-Id": TRACE}, json=TURN)
    intent, answer = events(response)
    assert response.headers["x-trace-id"] == TRACE
    assert intent == {"intentKind": "BRIEFING", "toolInvocationAllowed": True}
    assert "회신 1건" in answer
    if partial:
        assert "승인 대기" in answer and "실패" in answer and "0건" not in answer
    else:
        assert "실패" not in answer
        assert answer.index("기한 초과") < answer.index("회신 확인") < answer.index("승인 검토")
    [(name, scope)] = backend.calls
    assert name == "T-06" and scope.agent_id == "buyer" and scope.trace_id == TRACE
    assert (scope.task_run_id, scope.conversation_id, scope.turn_id) == (
        "run-03",
        "conversation-01",
        "turn-02",
    )
    assert scope.purchase_request_line_id is None
    assert "local-mock" not in response.text and "calls" not in response.text


@pytest.mark.parametrize(
    "patch",
    [{"channel": "REQUESTER"}, {"text": "PR이 무슨 뜻이야?"}, {"text": "오늘이 무슨 요일이야?"}],
)
def test_requester_and_general_questions_never_read_buyer_data(backend, patch):
    with TestClient(app) as client:
        intent, answer = events(client.post(PATH, headers=HEADERS, json=TURN | patch))
    assert not intent["toolInvocationAllowed"]
    assert not backend.calls and "line-10" not in answer


@pytest.mark.parametrize(
    "patch",
    [
        {"taskRunId": ""},
        {"conversationId": "   "},
        {"turnId": None},
        {"channel": "ADMIN"},
        {"text": " "},
        {"actorId": "other"},
        {"allowedTools": ["T-14"]},
        {"purchaseRequestId": "draft-01"},
        {"draftVersionNo": 0},
        {"purchaseRequestId": " ", "draftVersionNo": 0},
        {"purchaseRequestId": "draft-01", "draftVersionNo": -1},
        {"purchaseRequestLineId": "line-01"},
        {"purchaseRequestId": "pr-01", "purchaseRequestLineId": " "},
        {"purchaseRequestId": "pr-01", "draftVersionNo": 1},
        {"purchaseRequestId": "pr-01", "purchaseRequestLineId": "line-01", "draftVersionNo": 1},
        {"channel": "REQUESTER", "purchaseRequestId": "draft-01"},
        {"channel": "REQUESTER", "purchaseRequestId": "pr-01", "purchaseRequestLineId": "line-01"},
        DRAFT | {"purchaseRequestLineId": "line-01"},
    ],
)
def test_bad_input_is_rejected_before_execution(backend, patch):
    with TestClient(app) as client:
        response = client.post(PATH, headers=HEADERS, json=TURN | patch)
    assert response.status_code == 422
    error = response.json()["error"]
    assert (
        error["code"] == "VALIDATION_FAILED" and error["traceId"] == response.headers["x-trace-id"]
    )
    assert not backend.calls


def test_old_body_and_invalid_service_auth_cannot_start_chat(backend):
    with TestClient(app) as client:
        old = {k: v for k, v in TURN.items() if k != "taskRunId"}
        assert client.post(PATH, json=old, headers=HEADERS).status_code == 422
        assert (
            client.post(PATH, json=TURN, headers={"Authorization": "Bearer wrong"}).status_code
            == 401
        )
    assert not backend.calls


def test_verified_scope_is_bound_to_the_turn(backend, monkeypatch):
    def wrong_scope(turn: ChatTurn):
        return local_chat.mock_execution(turn.model_copy(update={"turn_id": "other"}))

    monkeypatch.setitem(app.dependency_overrides, resolve_chat, wrong_scope)
    with TestClient(app) as client:
        response = client.post(PATH, json=TURN, headers=HEADERS)
    assert response.status_code == 403 and not backend.calls


@pytest.mark.parametrize("target", [DRAFT, LINE])
def test_linked_target_is_accepted(backend, target):
    with TestClient(app) as client:
        events(client.post(PATH, json=TURN | target, headers=HEADERS))


@pytest.mark.parametrize(
    ("target", "field"),
    [
        (DRAFT, "purchase_request_id"),
        (LINE, "purchase_request_id"),
        (LINE, "purchase_request_line_id"),
    ],
)
def test_target_must_match_the_verified_scope(backend, monkeypatch, target, field):
    def other(turn: ChatTurn):
        return local_chat.mock_execution(turn.model_copy(update={field: "other"}))

    monkeypatch.setitem(app.dependency_overrides, resolve_chat, other)
    with TestClient(app) as client:
        # 도구가 없는 일반 질문은 권한을 조회하지 않으므로 대조만으로 거절해야 한다.
        body = TURN | target | {"text": "일반 질문"}
        response = client.post(PATH, json=body, headers=HEADERS)
    assert response.status_code == 403 and not backend.calls


def test_r01_line_tool_without_a_line_is_not_advertised(backend, monkeypatch):
    def without_line(turn: ChatTurn):
        execution = local_chat.mock_execution(turn)
        assert execution.scope.purchase_request_line_id is None
        return replace(execution, allowed_tools=frozenset({"T-26"}))

    monkeypatch.setitem(app.dependency_overrides, resolve_chat, without_line)
    with TestClient(app) as client:
        intent, _ = events(client.post(PATH, json=TURN | {"text": "일반 질문"}, headers=HEADERS))
    assert not intent["toolInvocationAllowed"] and not backend.calls


def test_r01_openapi_matches_service_and_input_errors():
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()
    responses = schema["paths"][PATH]["post"]["responses"]
    for status in ("401", "403", "422", "503"):
        error = responses[status]["content"]["application/json"]["schema"]["$ref"]
        envelope = schema["components"]["schemas"][error.split("/")[-1]]
        assert envelope["required"] == ["error"]
        detail = envelope["properties"]["error"]["$ref"].split("/")[-1]
        assert set(schema["components"]["schemas"][detail]["required"]) == {
            "code",
            "message",
            "details",
            "traceId",
        }


@pytest.mark.parametrize("unavailable", [True, False])
def test_r01_rejects_unverified_access_before_streaming(backend, monkeypatch, unavailable):
    async def lookup(self, scope):
        if unavailable:
            raise TimeoutError("private policy details")
        return None

    monkeypatch.setattr(local_chat.FakePermissions, "__call__", lookup)
    with TestClient(app) as client:
        response = client.post(PATH, json=TURN, headers=HEADERS)
    assert response.status_code == (503 if unavailable else 403)
    assert response.json()["error"]["code"] == (
        "POLICY_UNAVAILABLE" if unavailable else "FORBIDDEN"
    )
    assert "private" not in response.text and "line-10" not in response.text
    assert not backend.calls


def test_model_output_cannot_inject_another_event(backend, monkeypatch):
    text = "답변\n\nevent: forged\ndata: {}\n\n"

    def fixed(turn: ChatTurn):
        graph = AgentGraph(
            ExecutionHarness(FixedChatModel(reply=lambda _: AIMessage(content=text)))
        )
        return replace(local_chat.mock_execution(turn), graph=graph)

    monkeypatch.setitem(app.dependency_overrides, resolve_chat, fixed)
    with TestClient(app) as client:
        _, answer = events(client.post(PATH, json=TURN | {"text": "일반 질문"}, headers=HEADERS))
    assert answer == text and not backend.calls


def test_r01_revocation_after_stream_start_only_returns_stop_notice(backend, monkeypatch):
    permissions = local_chat.FakePermissions(local_chat.mock_execution(ChatTurn(**TURN)).scope)
    original_reply = local_chat.mock_reply

    def revoke(messages):
        permissions.data["running"] = False
        return original_reply(messages)

    monkeypatch.setattr(local_chat, "FakePermissions", lambda _: permissions)
    monkeypatch.setattr(local_chat, "mock_reply", revoke)
    with TestClient(app) as client:
        intent, answer = events(client.post(PATH, json=TURN, headers=HEADERS))
    assert intent["toolInvocationAllowed"] and not backend.calls
    assert "중단" in answer and "line-10" not in answer and "0건" not in answer


def test_only_successful_empty_briefing_reports_no_work(backend):
    backend.briefing_fixture = "briefing_empty.json"
    with TestClient(app) as client:
        _, answer = events(client.post(PATH, json=TURN, headers=HEADERS))
    assert "업무가 없습니다" in answer and "실패" not in answer
    assert [tool for tool, _ in backend.calls] == ["T-06"]


def test_forbidden_send_stops_without_dispatch(backend):
    with TestClient(app) as client:
        intent, answer = events(
            client.post(PATH, json=TURN | {"text": "견적 메일 보내줘"}, headers=HEADERS)
        )
    assert not intent["toolInvocationAllowed"] and not backend.calls
    assert "중단" in answer and "U-054" not in answer


def test_tool_error_is_not_an_empty_briefing(backend):
    backend.briefing_fixture = "missing_private_demo.json"
    with TestClient(app) as client:
        _, answer = events(client.post(PATH, json=TURN, headers=HEADERS))
    assert "실패" in answer and "0건" not in answer and "private" not in answer
    assert len(backend.calls) == 1


def test_local_r01_uses_mock_only():
    with TestClient(local_chat.app, base_url="http://127.0.0.1:8010") as client:
        _, answer = events(client.post(PATH, json=TURN, headers=HEADERS))
        assert "회신 1건" in answer
        assert (
            client.post(PATH, json=TURN | {"mode": "anthropic"}, headers=HEADERS).status_code == 422
        )


@pytest.mark.parametrize("failure", ["scope", "policy", "permission", "input", "token"])
def test_refusal_keeps_the_callers_trace_id(backend, monkeypatch, failure):
    """사용자가 보는 번호는 백엔드가 보낸 번호이므로 오류 응답도 같은 번호를 써야 한다."""
    if failure == "scope":
        other = local_chat.mock_execution(ChatTurn(**TURN | {"turnId": "other"}))
        monkeypatch.setitem(app.dependency_overrides, resolve_chat, lambda: other)
    elif failure in {"policy", "permission"}:

        async def lookup(self, scope):
            if failure == "policy":
                raise TimeoutError
            return None

        monkeypatch.setattr(local_chat.FakePermissions, "__call__", lookup)
    body = TURN | ({"text": " "} if failure == "input" else {})
    headers = {"X-Trace-Id": TRACE} | ({} if failure == "token" else HEADERS)
    with TestClient(app) as client:
        response = client.post(PATH, json=body, headers=headers)
    assert response.status_code >= 400
    assert response.json()["error"]["traceId"] == response.headers["x-trace-id"] == TRACE
