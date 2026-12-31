"""요청자 채팅. 분류부터 답변까지 R-01로 이어지는지 확인한다. 의도와 답변은 고정 모델이 정한다."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from venfit_agent import requester
from venfit_agent.chat import ChatTurn, RequesterExecution, resolve_chat
from venfit_agent.consent import splitter
from venfit_agent.harness import ExecutionHarness, RunContext, ToolGrant
from venfit_agent.intent import classifier
from venfit_agent.main import app
from venfit_agent.orchestration import AgentGraph
from venfit_agent.requester import NOT_LOOKED_UP, NOT_SAVED
from venfit_agent.roles import AGENTS

from .fakes.backend import FakePermissions
from .fakes.chat import FixedChatModel
from .fakes.http_tools import HttpTools
from .fakes.tools.server import create_app
from .local_chat import resolve_mock_chat
from .test_chat_api import HEADERS, PATH, TURN

FAILED = "요청 처리에 실패했습니다. 잠시 후 다시 시도해 주세요."


def fixed(reply):
    return FixedChatModel(reply=reply)


def role(messages):
    return messages[0].text.splitlines()[0]


@pytest.fixture
def ask(monkeypatch):
    """질문을 보내고 (이벤트 목록, 모델이 불린 순서, 분류기가 받은 초안 여부)를 돌려준다."""

    def send(intents, *, reply=None, tools=(), split=None, lookup=None, status=200, **body):
        seen, drafts = [], []

        def classify(messages):
            seen.append("분류")
            drafts.append(json.loads(messages[-1].text)["작성 중인 초안"])
            return AIMessage(
                intents if isinstance(intents, str) else json.dumps({"intents": intents})
            )

        def answer(messages):
            seen.append(role(messages))
            return reply(messages) if reply else AIMessage(f"{role(messages)} 답변")

        def execution(turn: ChatTurn):
            scope = RunContext(
                tenant_id="demo",
                actor_id="local-requester",
                agent_id="requester",
                stage="DEMO",
                channel="REQUESTER",
                task_run_id=turn.task_run_id,
                trace_id="t",
                conversation_id=turn.conversation_id,
                turn_id=turn.turn_id,
                purchase_request_id=turn.purchase_request_id,
            )
            harness = ExecutionHarness(
                fixed(answer), tools, lookup_permissions=lookup or FakePermissions(scope)
            )
            return RequesterExecution(
                scope=scope,
                graph=AgentGraph(harness),
                classifier=classifier(fixed(classify)),
                splitter=splitter(fixed(lambda _: AIMessage(json.dumps(split)))),
            )

        monkeypatch.setitem(app.dependency_overrides, resolve_chat, execution)
        with TestClient(app) as client:
            response = client.post(
                PATH,
                headers=HEADERS,
                json=TURN | {"channel": "REQUESTER", "text": "합성 문장"} | body,
            )
        assert response.status_code == status
        if status != 200:
            return response.json()["error"]["code"], seen, drafts
        frames = [frame.splitlines() for frame in response.text.rstrip().split("\n\n")]
        return [(e[7:], json.loads(d[6:])) for e, d in frames], seen, drafts

    return send


def texts(events):
    return [data["text"] for name, data in events if name == "message.delta"]


def test_each_part_is_answered_in_order_with_its_own_intent_event(ask):
    events, seen, _ = ask(["NEW_REQUEST", "GENERAL"])
    requester_name, intake = AGENTS["requester"].name, AGENTS["intake"].name
    assert events == [
        ("turn.started", {"turnId": TURN["turnId"]}),
        ("intent", {"intentKind": "GENERAL", "toolInvocationAllowed": False}),
        ("intent", {"intentKind": "NEW_REQUEST", "toolInvocationAllowed": False}),
        ("message.delta", {"text": f"{requester_name} 답변"}),
        ("message.delta", {"text": f"\n\n{intake} 답변\n\n{NOT_SAVED}"}),
        ("turn.completed", {}),
    ]
    assert seen == ["분류", requester_name, intake]


def test_status_question_answers_from_the_lookup(ask, tmp_path):
    api = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite")))

    def reply(messages):
        if messages[-1].type == "tool":
            return AIMessage(messages[-1].text)
        call = {"name": "T-05", "args": {"item_name": "너트"}, "id": f"c{len(messages)}"}
        return AIMessage("", tool_calls=[call])

    events, _, _ = ask(
        ["STATUS"],
        reply=reply,
        tools=api.requester_tools(),
        purchaseRequestId="pr-demo",
        draftVersionNo=1,
    )
    assert events[1] == ("intent", {"intentKind": "STATUS", "toolInvocationAllowed": True})
    [answer] = texts(events)
    label, _, data = answer.partition("\n")
    assert label == "[PR-0003]" and json.loads(data)["status"]["lines"]


def test_status_question_without_a_lookup_says_it_could_not_check(ask):
    events, seen, _ = ask(["STATUS"])
    assert events[1] == ("intent", {"intentKind": "STATUS", "toolInvocationAllowed": False})
    assert "조회 결과를 확인하지 못해" in texts(events)[0] and seen == ["분류"]


def search(*searches):
    """첫 실행에서 차례로 찾고, 이어지는 실행에서는 첫 조건으로만 다시 찾는 모델"""

    def reply(messages):
        done = [m for m in messages if m.type == "tool"]
        todo = searches[:1] if "이번에 답할 구매요청은" in messages[0].text else searches
        if len(done) == len(todo):
            return AIMessage("합성 답변")
        call = {"name": "T-05", "args": todo[len(done)], "id": f"c{len(done)}"}
        return AIMessage("", tool_calls=[call])

    return reply


@pytest.fixture
def ask_status(ask, tmp_path):
    api = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite")))

    def send(*searches):
        draft = {"purchaseRequestId": "pr-demo", "draftVersionNo": 1}
        return ask(["STATUS"], reply=search(*searches), tools=api.requester_tools(), **draft)[0]

    return send


def test_unclear_request_sends_its_candidates_after_the_question(ask_status):
    events = ask_status({"item_name": "너트"}, {"item_name": "모터"})
    assert [name for name, _ in events[2:]] == [
        "message.delta",
        "message.delta",
        "target.choice",
        "turn.completed",
    ]
    answer, question = texts(events)
    assert answer == "[PR-0003]\n합성 답변"
    candidates = events[4][1]["candidates"]
    assert len(candidates) > 1
    for row in candidates:
        assert row.keys() == {"purchaseRequestId", "erpPrNo", "itemNames"}
        assert f"{row['erpPrNo']} ({', '.join(row['itemNames'])})" in question


def test_request_not_found_sends_no_choice(ask_status):
    events = ask_status({"erp_pr_no": "PR-9999"})
    assert "찾지 못했습니다" in texts(events)[0]
    assert "target.choice" not in [name for name, _ in events]


def test_malformed_status_is_not_answered(ask_status, monkeypatch):
    async def malformed(self, method, path, *args, **kwargs):
        return (
            {"status": "IN_PROGRESS"}
            if path.endswith("/status")
            else await request(self, method, path, *args, **kwargs)
        )

    request = HttpTools.request
    monkeypatch.setattr(HttpTools, "request", malformed)
    [answer] = texts(ask_status({}))
    assert "조회 결과를 확인하지 못해" in answer


def test_status_answer_without_calling_the_lookup_is_withheld(ask, tmp_path):
    api = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite")))
    draft = {"purchaseRequestId": "pr-demo", "draftVersionNo": 1}
    events, _, _ = ask(["STATUS"], tools=api.requester_tools(), **draft)
    assert texts(events) == [NOT_LOOKED_UP]


def test_lookup_that_is_not_granted_is_not_advertised(ask, tmp_path):
    async def lookup(scope):
        return ToolGrant(scope=scope, running=True, tools=frozenset())

    api = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite")))
    events, seen, _ = ask(["STATUS"], tools=api.requester_tools(), lookup=lookup)
    assert events[1] == ("intent", {"intentKind": "STATUS", "toolInvocationAllowed": False})
    assert "중단" in texts(events)[0] and seen == ["분류"]


@pytest.mark.parametrize(
    ("unavailable", "status", "code"),
    [(True, 503, "POLICY_UNAVAILABLE"), (False, 403, "FORBIDDEN")],
)
@pytest.mark.parametrize("intents", [["NEW_REQUEST"], ["GENERAL"]])
def test_permission_is_checked_before_the_first_model_call(ask, intents, unavailable, status, code):
    async def lookup(_):
        if unavailable:
            raise TimeoutError
        return None

    assert ask(intents, lookup=lookup, status=status) == (code, [], [])


@pytest.mark.parametrize("content", ["새 요청 같아요", '{"intents":["BUY"]}'])
def test_unclassified_message_ends_with_a_failure_notice(ask, content):
    events, seen, _ = ask(content)
    assert [name for name, _ in events] == ["turn.started", "message.delta", "turn.completed"]
    assert texts(events) == [FAILED] and seen == ["분류"]


def test_unexpected_error_in_one_part_keeps_the_other_answers(ask, monkeypatch, caplog):
    run_intent = requester.run_intent

    async def broken(graph, scope, text, intent, **kwargs):
        if intent == "STATUS":
            raise KeyError("합성 업무 내용")
        return await run_intent(graph, scope, text, intent, **kwargs)

    monkeypatch.setattr(requester, "run_intent", broken)
    events, _, _ = ask(
        ["GENERAL", "STATUS", "NEW_REQUEST"], purchaseRequestId="pr-demo", draftVersionNo=1
    )
    first, second, third = texts(events)
    assert "답변" in first and second == f"\n\n{FAILED}" and "답변" in third
    assert events[-1][0] == "turn.completed"
    assert caplog.messages == ["requester route failed: STATUS"]
    [record] = caplog.records
    assert (record.pr_id, record.agent_id) == ("pr-demo", "requester")


@pytest.mark.parametrize(
    ("draft", "expected"),
    [
        ({}, False),
        ({"purchaseRequestId": "pr-demo", "draftVersionNo": 1}, False),
        ({"purchaseRequestId": "pr-demo", "draftVersionNo": 2}, True),
    ],
)
def test_empty_draft_does_not_count_as_a_draft(ask, draft, expected):
    events, seen, drafts = ask(["DRAFT_UPDATE"], **draft)
    assert drafts == [expected]
    assert ("작성 중인 초안이 없습니다" in texts(events)[0]) is not expected
    assert (AGENTS["intake"].name in seen) is expected
    assert (NOT_SAVED in texts(events)[0]) is expected


def test_goods_mixed_with_services_are_not_sent_to_intake_before_consent(ask):
    line = {"quotes": ["씰 2개"], "itemName": "씰", "requestedQty": "2", "requestedUom": "개"}
    split = {"lines": [line], "excluded": ["교체 작업"], "registeredChanges": []}
    events, seen, _ = ask(
        ["NEW_REQUEST", "OUT_OF_SCOPE"], split=split, text="씰 2개 사고 교체 작업도 맡길게"
    )
    assert "교체 작업" in texts(events)[-1] and AGENTS["intake"].name not in seen
    included = {"rawText": "씰 2개", "itemName": "씰", "requestedQty": "2", "requestedUom": "개"}
    data = {"includedLines": [included], "excludedServices": ["교체 작업"]}
    assert events[-2:] == [("scope.consent.required", data), ("turn.completed", {})]


def test_mock_chat_reaches_intake(monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, resolve_chat, resolve_mock_chat)
    with TestClient(app) as client:
        body = TURN | {"channel": "REQUESTER", "text": "볼트 10개 구매 요청"}
        response = client.post(PATH, headers=HEADERS, json=body)
    assert '"NEW_REQUEST"' in response.text and "희망 입고일" in response.text
