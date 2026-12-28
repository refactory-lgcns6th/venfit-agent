import asyncio
import json
from typing import get_args

import httpx
import pytest
from langchain.tools import tool
from langchain_core.messages import AIMessage

from venfit_agent.harness import ExecutionHarness
from venfit_agent.intent import Intent
from venfit_agent.orchestration import AgentGraph
from venfit_agent.requester import ROUTES, run_intent
from venfit_agent.roles import AGENTS

from .fakes.backend import FakePermissions, grant_test_tools
from .fakes.chat import FixedChatModel
from .fakes.http_tools import HttpTools
from .fakes.tools.server import create_app
from .test_orchestration import context

LOOKUP = AIMessage(content="", tool_calls=[{"name": "T-23", "args": {}, "id": "lookup-1"}])
SCOPE = context("requester", None)


def run(intent, reply, lookup=grant_test_tools):
    """결과, 모델 호출마다 받은 역할과 문장, 조회 횟수를 돌려준다."""
    seen, lookups = [], []

    @tool("T-23")
    def conversations() -> str:
        """지난 대화 모의 조회."""
        lookups.append(1)
        return "합성 대화"

    def record(messages):
        seen.append((messages[0].text.splitlines()[0], messages[-1].text))
        return reply(messages)

    harness = ExecutionHarness(
        FixedChatModel(reply=record), [conversations], lookup_permissions=lookup
    )
    result = asyncio.run(run_intent(AgentGraph(harness), SCOPE, "합성 문장", intent))
    return result, seen, len(lookups)


def test_every_intent_has_a_route_and_only_status_opens_lookups():
    assert set(ROUTES) == set(get_args(Intent))
    assert [intent for intent, (tools, _) in ROUTES.items() if tools] == ["STATUS"]


@pytest.mark.parametrize("intent", ["NEW_REQUEST", "DRAFT_UPDATE"])
def test_purchase_work_goes_to_intake_without_asking_the_requester_model(intent):
    result, seen, _ = run(intent, lambda _: AIMessage(content="희망 입고일을 알려주세요."))
    assert (result.status, result.path) == ("DONE", ("requester", "intake"))
    assert seen == [(AGENTS["intake"].name, "합성 문장")]


def test_status_question_can_look_up_and_stays_with_the_requester():
    result, _, lookups = run(
        "STATUS", lambda m: AIMessage(content="견적 단계") if m[-1].type == "tool" else LOOKUP
    )
    assert (result.status, result.path, lookups) == ("DONE", ("requester",), 1)


@pytest.mark.parametrize("intent", ["GENERAL", "OUT_OF_SCOPE"])
def test_other_questions_never_look_up_or_hand_off(intent):
    checked = []

    async def lookup(scope):
        checked.append(scope)
        return await grant_test_tools(scope)

    result, _, _ = run(intent, lambda _: AIMessage(content="설명"), lookup)
    assert (result.status, result.path, checked) == ("DONE", ("requester",), [])

    result, _, lookups = run(intent, lambda _: LOOKUP)
    assert (result.status, result.reason, lookups) == ("STOPPED", "TOOL_NOT_ALLOWED", 0)

    result, _, _ = run(intent, lambda _: AIMessage(content='{"delegate_to":"intake"}'))
    assert (result.reason, result.path) == ("DELEGATION_NOT_ALLOWED", ("requester",))


def test_handoff_stops_before_any_model_call_when_permission_is_gone():
    async def revoked(_):
        return None

    result, seen, _ = run("NEW_REQUEST", lambda _: AIMessage(content="접수"), revoked)
    assert (result.status, result.reason, seen) == ("STOPPED", "PERMISSION_DENIED", [])


def test_status_answer_without_a_lookup_is_thrown_away():
    result, _, lookups = run("STATUS", lambda _: AIMessage(content="현재 견적 단계입니다."))
    assert (result.status, result.reason, lookups) == ("STOPPED", "LOOKUP_REQUIRED", 0)
    assert result.answer is None


@pytest.mark.parametrize("registered", [[], ["T-26"]])
def test_status_question_stops_before_the_model_when_nothing_can_be_looked_up(registered):
    seen = []

    @tool("T-26")
    def records() -> str:
        """품목행이 있어야 열리는 모의 조회."""
        return "합성 기록"

    harness = ExecutionHarness(
        FixedChatModel(reply=lambda m: seen.append(m) or AIMessage(content="견적 단계")),
        [records] if registered else [],
        lookup_permissions=grant_test_tools,
    )
    result = asyncio.run(run_intent(AgentGraph(harness), SCOPE, "어디까지 됐어?", "STATUS"))
    assert (result.status, result.reason, seen) == ("STOPPED", "LOOKUP_UNAVAILABLE", [])


def ask_status(tmp_path, args, name="T-05", **change):
    """더미 도구 API를 한 번 부르고, 받은 자료를 그대로 답하는 모델로 실행한다."""
    scope = SCOPE.model_copy(
        update={"actor_id": "local-requester", "purchase_request_id": "pr-demo", **change}
    )
    api = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite")))
    call = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "status-1"}])
    harness = ExecutionHarness(
        FixedChatModel(reply=lambda m: AIMessage(m[-1].text) if m[-1].type == "tool" else call),
        api.requester_tools(),
        lookup_permissions=FakePermissions(scope),
    )
    return asyncio.run(run_intent(AgentGraph(harness), scope, "어디까지 됐어?", "STATUS"))


@pytest.mark.parametrize("args", [{}, {"erp_pr_no": "PR-0001"}])
def test_requester_gets_the_looked_up_stage_of_their_own_request(tmp_path, args):
    result = ask_status(tmp_path, args)
    assert (result.status, result.path) == ("DONE", ("requester",))
    lines = json.loads(result.answer)["status"]["lines"]
    assert [(line["itemName"], line["stage"]) for line in lines] == [
        ("밸브", "QUOTATION"),
        ("볼트", "WAITING"),
    ]


def test_someone_elses_request_looks_the_same_as_a_missing_one(tmp_path):
    answers = [
        ask_status(tmp_path, {"erp_pr_no": number}).answer for number in ("PR-0002", "PR-9999")
    ]
    assert [json.loads(answer) for answer in answers] == [{"candidates": []}] * 2


def test_item_name_shared_by_several_requests_returns_only_my_candidates(tmp_path):
    found = json.loads(ask_status(tmp_path, {"item_name": "볼트"}).answer)["candidates"]
    numbers = [int(row["erpPrNo"].removeprefix("PR-")) for row in found]
    assert len(numbers) > 1 and all(number % 2 for number in numbers)  # 더미는 홀수만 본인 요청


@pytest.mark.parametrize(
    "change",
    [
        {"purchase_request_id": "pr-2"},
        {"purchase_request_line_id": "line-20"},
        {"actor_id": "revoked"},
    ],
)
def test_status_of_a_request_outside_my_permission_is_blocked(tmp_path, change):
    result = ask_status(tmp_path, {}, **change)
    assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
    assert (result.answer, result.artifacts) == (None, ())
    assert all(call.status == "BLOCKED" for call in result.calls)


def test_work_records_open_once_the_line_is_known(tmp_path):
    result = ask_status(tmp_path, {}, "T-26", purchase_request_line_id="line-10")
    assert result.status == "DONE" and "밸브 견적 회신 도착" in result.answer
    assert "볼트" not in result.answer

    result = ask_status(tmp_path, {}, "T-26")
    assert (result.status, result.reason) == ("STOPPED", "TOOL_NOT_ALLOWED")
