import asyncio
from typing import get_args

import pytest
from langchain.tools import tool
from langchain_core.messages import AIMessage

from venfit_agent.harness import ExecutionHarness
from venfit_agent.intent import Intent
from venfit_agent.orchestration import AgentGraph
from venfit_agent.requester import ROUTES, run_intent
from venfit_agent.roles import AGENTS

from .fakes.backend import grant_test_tools
from .fakes.chat import FixedChatModel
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
