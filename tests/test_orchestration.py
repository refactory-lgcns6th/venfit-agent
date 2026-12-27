import asyncio
import json
from typing import get_args

import pytest
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, ToolMessage

from venfit_agent.harness import ExecutionHarness, RunContext
from venfit_agent.harness.state import AgentId, RunState
from venfit_agent.orchestration import AgentGraph, MetadataGrant
from venfit_agent.roles import AGENTS

from .fakes.backend import FakeBackend, FakeReservations, grant_test_tools
from .fakes.chat import FixedChatModel


def context(agent="buyer", line="line-10", *, tenant="demo"):
    channel = {"buyer": "BUYER", "requester": "REQUESTER"}.get(agent)
    return RunContext(
        tenant_id=tenant,
        actor_id="employee",
        task_run_id=f"run-{line}",
        trace_id="trace",
        agent_id=agent,
        stage="DEMO",
        channel=channel,
        conversation_id=f"chat-{line}" if channel else None,
        turn_id="turn-1" if channel else None,
        purchase_request_id="pr-1" if line else None,
        purchase_request_line_id=line,
    )


def delegate(name, **extra):
    return AIMessage(content=json.dumps({"delegate_to": name, **extra}))


def graph(reply, tools=(), reserve=None):
    return AgentGraph(
        ExecutionHarness(FixedChatModel(reply=reply), tools, lookup_permissions=grant_test_tools),
        reserve_metadata=reserve,
    )


def test_graph_registers_exactly_seven_roles_and_only_designated_edges():
    runtime = graph(lambda _: pytest.fail("compile must not call the model"))
    assert set(runtime.graph.nodes) - {"__start__"} == set(AGENTS) == set(get_args(AgentId))
    assert {name: set(spec.delegates) for name, spec in AGENTS.items() if spec.delegates} == {
        "requester": {"intake"},
        "buyer": {"recommendation", "quotation", "negotiation"},
        "recommendation": {"metadata"},
    }


@pytest.mark.parametrize("name", ["quotation", "recommendation", "negotiation"])
def test_background_line_work_has_to_identify_a_line(name):
    runtime = graph(lambda _: pytest.fail("no line"))
    result = asyncio.run(runtime.run(context(name, None), "실행"))
    assert result.reason == "LINE_REQUIRED" and result.path == ()


def test_requester_to_intake_changes_role_without_changing_scope_or_tool_grants():
    seen = []

    @tool("T-02")
    def item(runtime: ToolRuntime[RunState]) -> str:
        """ERP 품목 기준정보 모의 조회."""
        seen.append(runtime.context.scope)
        return "모의 품목"

    def reply(messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="희망 입고일을 알려주세요.")
        if "요청자 오케스트레이터" in messages[0].text:
            return delegate("intake")
        assert "요청 접수" in messages[0].text and messages[-1].text == "볼트 10개"
        return AIMessage(content="", tool_calls=[{"name": "T-02", "args": {}, "id": "item-1"}])

    scope = context("requester", None)
    runtime = graph(reply, [item])
    result = asyncio.run(
        runtime.run(scope, "볼트 10개", allowed_delegates={"intake"}, allowed_tools={"T-02"})
    )
    assert result.scope == scope
    assert result.path == ("requester", "intake")
    assert seen == [scope.model_copy(update={"agent_id": "intake"})]
    assert result.status == "DONE" and "희망 입고일" in result.answer
    assert [c.name for c in result.calls] == ["model", "model", "T-02", "model"]
    denied = asyncio.run(runtime.run(scope, "볼트 10개", allowed_delegates={"intake"}))
    assert denied.reason == "TOOL_NOT_ALLOWED" and len(seen) == 1


@pytest.mark.parametrize("target", ["recommendation", "quotation", "negotiation"])
def test_buyer_hands_off_to_one_line_agent(target):
    def reply(messages):
        if "구매 담당자 오케스트레이터" in messages[0].text:
            return delegate(target)
        return AIMessage(content=AGENTS[target].name)

    result = asyncio.run(graph(reply).run(context(), "품목 업무", allowed_delegates={target}))
    assert result.path == ("buyer", target)
    assert result.status == "DONE" and result.answer == AGENTS[target].name


@pytest.mark.parametrize(
    ("scope", "proposal", "allowed"),
    [
        (context("requester"), "quotation", {"quotation"}),
        (context(), "metadata", {"metadata"}),
        (context(), "buyer", {"buyer"}),
        (context(), "quotation", set()),
        (context("buyer", None), "recommendation", {"recommendation"}),
        (context("quotation"), "negotiation", {"negotiation"}),
        (context(), "erp", {"erp"}),
    ],
)
def test_illegal_delegation_stops_before_running_child(scope, proposal, allowed):
    result = asyncio.run(
        graph(lambda _: delegate(proposal)).run(scope, "요청", allowed_delegates=allowed)
    )
    assert result.status == "STOPPED" and not result.answer
    assert result.path == (scope.agent_id,) and len(result.calls) == 1


@pytest.mark.parametrize("target", ["quotation", "metadata", "requester"])
def test_handoff_chosen_by_code_cannot_leave_the_designated_edges(target):
    runtime = graph(lambda _: pytest.fail("must stop before the model"))
    result = asyncio.run(runtime.run(context("requester"), "요청", handoff=target))
    assert (result.reason, result.path) == ("DELEGATION_NOT_ALLOWED", ("requester",))


def test_model_cannot_override_delegated_line_or_permissions():
    runtime = graph(
        lambda _: delegate("quotation", purchaseRequestLineId="other", allowed_tools=["T-14"])
    )
    result = asyncio.run(runtime.run(context(), "견적", allowed_delegates={"quotation"}))
    assert (result.status, result.reason) == ("STOPPED", "INVALID_DELEGATION")
    assert result.path == ("buyer",)


def test_metadata_is_never_an_entry_point_and_requires_reservation():
    runtime = graph(lambda _: delegate("metadata"))
    result = asyncio.run(runtime.run(context("metadata"), "직접 실행"))
    assert result.status == "STOPPED" and not result.calls and not result.path
    unreserved = asyncio.run(
        runtime.run(context("recommendation"), "추천", allowed_delegates={"metadata"})
    )
    assert unreserved.status == "STOPPED" and unreserved.path == ("recommendation",)


def test_recommendation_delegates_only_reserved_targets_and_receives_result():
    reserved = []

    async def reserve(scope):
        reserved.append(scope)
        return MetadataGrant(
            scope=scope.model_copy(update={"trace_id": "other"}),  # not a permission condition
            eval_run_id="eval-demo",
            call_no=1,
            targets={"vendor-demo": ("CERT",)},
        )

    def reply(messages):
        prompt, question = messages[0].text, messages[-1].text
        if "메타데이터 에이전트" in prompt:
            assert "다른 정보" not in question
            assert json.loads(question)["targets"] == {"vendor-demo": ["CERT"]}
            return AIMessage(content="인증 근거 미확인")
        if "인증 근거 미확인" in question:
            return AIMessage(content="필수 인증을 확인할 수 없어 추천을 보류합니다.")
        return delegate("metadata")

    scope = context("recommendation")
    result = asyncio.run(
        graph(reply, reserve=reserve).run(scope, "다른 정보", allowed_delegates={"metadata"})
    )
    assert result.status == "DONE" and "추천을 보류" in result.answer
    assert result.path == ("recommendation", "metadata", "recommendation")
    assert reserved == [scope]
    assert [c.name for c in result.calls] == ["model", "T-10", "model", "model"]


def test_wrong_line_reservation_cannot_start_metadata():
    async def reserve(scope):
        return MetadataGrant(
            scope=context("recommendation", "other"),
            eval_run_id="demo",
            call_no=1,
            targets={"vendor": ("CERT",)},
        )

    runtime = graph(lambda _: delegate("metadata"), reserve=reserve)
    result = asyncio.run(
        runtime.run(context("recommendation"), "추천", allowed_delegates={"metadata"})
    )
    assert result.status == "STOPPED" and result.path == ("recommendation",)
    assert result.reason == "METADATA_SCOPE_MISMATCH"


def test_parallel_recommendations_keep_limits_and_failures_isolated():
    reservations = FakeReservations()

    async def reserve(scope):
        if scope.purchase_request_line_id == "broken":
            raise TimeoutError("private backend failure")
        return await reservations(scope)

    def reply(messages):
        if "메타데이터 에이전트" in messages[0].text:
            return AIMessage(content='{"result":"UNRESOLVED"}')
        if "UNRESOLVED" in messages[-1].text:
            return AIMessage(content="미확인")
        return delegate("metadata")

    runtime = graph(reply, reserve=reserve)

    async def run_all():
        scopes = [context("recommendation") for _ in range(4)]
        scopes.extend(
            [
                context("recommendation", "line-20"),
                context("recommendation", tenant="second"),
                context("recommendation", "broken"),
            ]
        )
        return await asyncio.gather(
            *(runtime.run(scope, "추천", allowed_delegates={"metadata"}) for scope in scopes)
        )

    results = asyncio.run(run_all())
    assert sorted(r.status for r in results[:4]) == ["DONE", "DONE", "DONE", "STOPPED"]
    assert [r.answer for r in results[4:6]] == ["미확인", "미확인"]
    assert results[-1].status == "FAILED" and results[-1].reason == "TOOL_ERROR"
    assert "private" not in repr(results)
    assert all(sum(c.name == "T-10" for c in r.calls) == 1 for r in results)


def test_no_second_metadata_handoff_after_return():
    def reply(messages):
        if "메타데이터 에이전트" in messages[0].text:
            return AIMessage(content="미확인")
        return delegate("metadata")

    runtime = graph(reply, reserve=FakeReservations())
    result = asyncio.run(
        runtime.run(context("recommendation"), "추천", allowed_delegates={"metadata"})
    )
    assert result.reason == "DELEGATION_NOT_ALLOWED"
    assert result.path == ("recommendation", "metadata", "recommendation")
    assert sum(c.name == "T-10" for c in result.calls) == 1


def test_child_failure_is_terminal_and_hides_raw_error():
    def reply(messages):
        if "구매 담당자 오케스트레이터" in messages[0].text:
            return delegate("negotiation")
        raise RuntimeError("private negotiation details")

    result = asyncio.run(graph(reply).run(context(), "협상", allowed_delegates={"negotiation"}))
    assert result.path == ("buyer", "negotiation") and result.reason == "MODEL_ERROR"
    assert result.status == "FAILED" and result.answer is None
    assert [c.status for c in result.calls] == ["OK", "ERROR"]
    assert "private" not in repr(result)


@pytest.mark.parametrize(
    ("access", "reason"),
    [("valid", "MODEL_ERROR"), ("revoked", "PERMISSION_DENIED"), ("unknown", "POLICY_UNAVAILABLE")],
)
def test_child_timeout_rechecks_caller_even_without_a_parent_tool_call(access, reason):
    backend = FakeBackend()
    failed = False

    async def lookup(scope):
        if failed and scope.agent_id == "buyer":
            if access == "unknown":
                raise TimeoutError("policy unavailable")
            if access == "revoked":
                return None
        return await grant_test_tools(scope)

    def reply(messages):
        nonlocal failed
        if "구매 담당자" in messages[0].text:
            return delegate("quotation")
        if isinstance(messages[-1], ToolMessage):
            failed = True
            raise TimeoutError("model unavailable")
        return AIMessage(content="", tool_calls=[{"name": "T-26", "args": {}, "id": "read"}])

    runtime = AgentGraph(
        ExecutionHarness(FixedChatModel(reply=reply), backend.tools(), lookup_permissions=lookup)
    )
    result = asyncio.run(
        runtime.run(context(), "비교", allowed_tools={"T-26"}, allowed_delegates={"quotation"})
    )
    assert result.path == ("buyer", "quotation") and result.scope == context()
    assert [(tool_id, scope.agent_id) for tool_id, scope in backend.calls] == [
        ("T-26", "quotation")
    ]
    assert result.answer is None and result.reason == reason
    if access == "valid":
        assert result.status == "FAILED" and len(result.artifacts) == 1
    else:
        assert result.status == "STOPPED" and not result.artifacts


def test_delegation_does_not_reset_repeated_tool_budget():
    calls = []

    @tool("T-26", response_format="content_and_artifact")
    def read(runtime: ToolRuntime[RunState]) -> tuple[str, str]:
        """업무 기록 조회."""
        role = runtime.context.scope.agent_id
        calls.append(role)
        return "ok", role

    def reply(messages):
        if len(calls) == 2 and "구매 담당자 오케스트레이터" in messages[0].text:
            return delegate("quotation")
        return AIMessage(
            content="", tool_calls=[{"name": "T-26", "args": {}, "id": f"id-{len(calls)}"}]
        )

    runtime = graph(reply, [read])
    result = asyncio.run(
        runtime.run(context(), "비교", allowed_tools={"T-26"}, allowed_delegates={"quotation"})
    )
    assert result.reason == "REPEATED_CALL"
    assert calls == ["buyer", "buyer", "quotation"]
    assert [a.data for a in result.artifacts] == calls
