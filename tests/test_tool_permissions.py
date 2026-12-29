import asyncio
import json

import pytest
from langchain.tools import tool
from langchain_core.messages import AIMessage, ToolMessage

from venfit_agent.harness import ExecutionHarness, RunContext, ToolGrant
from venfit_agent.harness.middleware import ExecutionMiddleware
from venfit_agent.harness.permissions import role_permissions
from venfit_agent.harness.state import ToolError
from venfit_agent.orchestration import AgentGraph
from venfit_agent.roles import AGENTS

from .fakes.backend import FakeBackend, FakePermissions, FakeReservations
from .fakes.chat import FixedChatModel


def buyer(**changes):
    fields = dict(
        tenant_id="demo",
        actor_id="local-buyer",
        agent_id="buyer",
        stage="DEMO",
        task_run_id="run",
        trace_id="trace",
        channel="BUYER",
        conversation_id="chat",
        turn_id="turn",
        purchase_request_id="pr-demo",
        purchase_request_line_id="line-10",
    )
    return RunContext(**(fields | changes))


def ask(*names):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": str(i)} for i, name in enumerate(names)],
    )


def briefing(messages):
    if isinstance(messages[-1], ToolMessage):
        return AIMessage(content="회신 1건")
    return ask("T-06")


def test_requested_tools_do_not_replace_a_current_permission_check():
    backend = FakeBackend()
    harness = ExecutionHarness(FixedChatModel(reply=briefing), backend.tools())
    result = asyncio.run(harness.run(buyer(), "오늘 할 일", allowed_tools={"T-06"}))
    assert (result.status, result.reason) == ("STOPPED", "POLICY_UNAVAILABLE")
    assert not backend.calls and not result.artifacts and result.answer is None


@pytest.mark.parametrize(
    ("agent", "expected"),
    [
        ("buyer", {"T-05", "T-06", "T-08", "T-09", "T-23", "T-26", "T-28"}),
        ("requester", {"T-05", "T-23", "T-26"}),
        ("intake", {"T-02", "T-07", "T-27"}),
        ("recommendation", {"T-07", "T-08", "T-09", "T-25", "T-28", "T-32"}),
        ("metadata", {"T-08", "T-09", "T-11", "T-12"}),
        ("quotation", {"T-01", "T-15", "T-26"}),
        ("negotiation", {"T-08", "T-19", "T-26", "T-29"}),
    ],
)
def test_model_visibility_and_dispatch_share_the_role_ceiling(agent, expected):
    channel = "REQUESTER" if agent in {"requester", "intake"} else "BUYER"
    scope = buyer(agent_id=agent, channel=channel)
    names = {f"T-{i:02}" for i in range(1, 35)} | {"U-017", "U-054", "U-096", "U-131"}
    seen, called = [], []

    class InspectModel(FixedChatModel):
        def bind_tools(self, tools, **kwargs):
            seen.append({t.name for t in tools})
            return super().bind_tools(tools, **kwargs)

    def make_tool(name):
        @tool(name)
        def read() -> str:
            """Synthetic test tool."""
            called.append(name)
            return "ok"

        return read

    async def overbroad_grant(_):
        return ToolGrant(scope=scope, running=True, tools=frozenset(names))

    def run(name):
        def reply(messages):
            if isinstance(messages[-1], ToolMessage):
                return AIMessage(content="완료")
            return ask(name)

        harness = ExecutionHarness(
            InspectModel(reply=reply),
            [make_tool(n) for n in names],
            lookup_permissions=overbroad_grant,
        )
        return asyncio.run(harness.run(scope, "조회", allowed_tools=names))

    allowed = min(expected)
    assert run(allowed).status == "DONE"
    assert run("T-10").reason == "TOOL_NOT_ALLOWED"
    assert seen and all(bound == expected for bound in seen)
    assert called == [allowed]


@pytest.mark.parametrize(
    "change",
    [
        {"tenant_id": "other"},
        {"actor_id": "other"},
        {"task_run_id": "other"},
        {"conversation_id": "other"},
        {"turn_id": "other"},
        {"stage": "other"},
        {"purchase_request_id": "other"},
        {"purchase_request_line_id": "other"},
    ],
)
def test_grant_for_another_scope_cannot_authorize_a_line_read(change):
    backend = FakeBackend()
    harness = ExecutionHarness(
        FixedChatModel(reply=lambda _: pytest.fail("unauthorized scope reached model")),
        backend.tools(),
        lookup_permissions=FakePermissions(buyer()),
    )
    result = asyncio.run(harness.run(buyer(**change), "기록", allowed_tools={"T-26"}))
    assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
    assert not backend.calls and not result.artifacts and not result.answer


@pytest.mark.parametrize("case", ["revoked", "stopped", "missing_stage", "error", "invalid"])
def test_unconfirmed_access_is_not_an_empty_result(case):
    scope = buyer(
        actor_id="revoked" if case == "revoked" else "local-buyer",
        stage=None if case == "missing_stage" else "DEMO",
    )
    backend = FakeBackend()
    permissions = FakePermissions(scope)
    permissions.data["running"] = case != "stopped"

    async def lookup(context):
        if case == "error":
            raise TimeoutError("private policy details")
        if case == "invalid":
            return True
        return await permissions(context)

    harness = ExecutionHarness(
        FixedChatModel(reply=briefing), backend.tools(), lookup_permissions=lookup
    )
    result = asyncio.run(harness.run(scope, "조회", allowed_tools={"T-06"}))
    assert result.status == "STOPPED"
    assert result.reason == (
        "PERMISSION_DENIED" if case in {"revoked", "stopped"} else "POLICY_UNAVAILABLE"
    )
    assert not backend.calls and not result.answer and not result.artifacts
    assert "private" not in repr(result)


def test_general_question_skips_policy_and_business_data():
    async def unexpected(_):
        pytest.fail("no business access expected")

    backend = FakeBackend()
    harness = ExecutionHarness(
        FixedChatModel(reply=lambda _: AIMessage(content="일반 답변")),
        backend.tools(),
        lookup_permissions=unexpected,
    )
    result = asyncio.run(harness.run(buyer(), "PR 뜻"))
    assert result.answer == "일반 답변" and not backend.calls


def test_narrower_grant_is_used_for_binding_and_cannot_be_overridden_by_model():
    scope = buyer()
    backend, permissions = FakeBackend(), FakePermissions(scope)
    permissions.data["actors"]["local-buyer"]["buyer"] = ["T-06", "T-08"]
    exposed = []

    class InspectModel(FixedChatModel):
        def bind_tools(self, tools, **kwargs):
            exposed.extend(t.name for t in tools)
            return super().bind_tools(tools, **kwargs)

    harness = ExecutionHarness(
        InspectModel(reply=lambda _: ask("T-06", "T-26")),
        backend.tools(),
        lookup_permissions=permissions,
    )
    result = asyncio.run(harness.run(scope, "조회", allowed_tools={"T-06", "T-08", "T-26"}))
    assert exposed == ["T-06"]
    assert result.reason == "TOOL_NOT_ALLOWED" and not backend.calls


def test_revocation_during_model_call_blocks_the_whole_batch():
    scope = buyer()
    backend, permissions = FakeBackend(), FakePermissions(scope)

    def reply(_):
        permissions.data["actors"]["local-buyer"]["buyer"].remove("T-26")
        return ask("T-06", "T-26")

    harness = ExecutionHarness(
        FixedChatModel(reply=reply), backend.tools(), lookup_permissions=permissions
    )
    result = asyncio.run(harness.run(scope, "조회", allowed_tools={"T-06", "T-26"}))
    assert result.reason == "PERMISSION_DENIED" and result.calls[-1].status == "BLOCKED"
    assert not backend.calls and not result.artifacts and not result.answer


def test_target_change_between_batch_validation_and_dispatch_stops_read():
    scope = buyer()
    backend, permissions = FakeBackend(), FakePermissions(scope)
    checks = 0

    async def lookup(context):
        nonlocal checks
        checks += 1
        if checks == 3:
            permissions.data["lines"]["line-10"] = "another-pr"
        return await permissions(context)

    harness = ExecutionHarness(
        FixedChatModel(reply=lambda _: ask("T-26")), backend.tools(), lookup_permissions=lookup
    )
    result = asyncio.run(harness.run(scope, "기록", allowed_tools={"T-26"}))
    assert result.reason == "PERMISSION_DENIED"
    assert (result.calls[-1].name, result.calls[-1].status) == ("T-26", "BLOCKED")
    assert not backend.calls and not result.artifacts


@pytest.mark.parametrize("timeout", [False, True])
def test_revocation_before_answer_hides_prior_evidence(timeout):
    scope = buyer()
    backend, permissions = FakeBackend(), FakePermissions(scope)

    def reply(messages):
        if isinstance(messages[-1], ToolMessage):
            permissions.data["running"] = False
            if timeout:
                raise TimeoutError("model unavailable")
        return briefing(messages)

    harness = ExecutionHarness(
        FixedChatModel(reply=reply), backend.tools(), lookup_permissions=permissions
    )
    result = asyncio.run(harness.run(scope, "브리핑", allowed_tools={"T-06"}))
    assert len(backend.calls) == 1 and result.reason == "PERMISSION_DENIED"
    assert result.answer is None and not result.artifacts


@pytest.mark.parametrize("policy_available", [True, False])
def test_model_error_preserves_evidence_only_with_confirmed_access(policy_available):
    scope = buyer()
    backend, permissions = FakeBackend(), FakePermissions(scope)
    failed = False

    def reply(messages):
        nonlocal failed
        if isinstance(messages[-1], ToolMessage):
            failed = True
            raise TimeoutError("model unavailable")
        return briefing(messages)

    async def lookup(context):
        if failed and not policy_available:
            raise TimeoutError("policy unavailable")
        return await permissions(context)

    harness = ExecutionHarness(
        FixedChatModel(reply=reply), backend.tools(), lookup_permissions=lookup
    )
    result = asyncio.run(harness.run(scope, "브리핑", allowed_tools={"T-06"}))
    assert len(backend.calls) == 1 and result.answer is None
    if policy_available:
        assert (result.status, result.reason) == ("FAILED", "MODEL_ERROR")
        assert [a.tool_id for a in result.artifacts] == ["T-06"]
    else:
        assert (result.status, result.reason) == ("STOPPED", "POLICY_UNAVAILABLE")
        assert not result.artifacts


@pytest.mark.parametrize("revoked", [None, "T-06", "T-26"])
def test_return_from_quotation_rechecks_the_buyers_used_tools(revoked):
    scope = buyer()
    backend, permissions = FakeBackend(), FakePermissions(scope)

    def reply(messages):
        if "구매 담당자" in messages[0].text:
            if isinstance(messages[-1], ToolMessage):
                return AIMessage(content='{"delegate_to":"quotation"}')
            return ask("T-06")
        if revoked:
            permissions.data["actors"]["local-buyer"]["buyer"].remove(revoked)
        return AIMessage(content="비교 완료")

    graph = AgentGraph(
        ExecutionHarness(
            FixedChatModel(reply=reply), backend.tools(), lookup_permissions=permissions
        )
    )
    result = asyncio.run(
        graph.run(scope, "비교", allowed_tools={"T-06"}, allowed_handoffs={"quotation"})
    )
    assert result.path == ("buyer", "quotation") and backend.calls == [("T-06", scope)]
    if revoked == "T-06":
        assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
        assert result.answer is None and not result.artifacts
    else:
        assert result.status == "DONE" and result.answer == "비교 완료"
        assert [a.tool_id for a in result.artifacts] == ["T-06"]


@pytest.mark.parametrize("blocked_role", ["buyer", "recommendation", "metadata", "reservation"])
def test_metadata_requires_both_roles_and_a_code_only_grant(blocked_role):
    scope = buyer()
    permissions, reservations = FakePermissions(scope), FakeReservations()
    roles = permissions.data["actors"]["local-buyer"]
    if blocked_role == "reservation":
        roles["recommendation"] = []
    else:
        del roles[blocked_role]

    def reply(messages):
        role = messages[0].text.splitlines()[0]
        assert "메타데이터" not in role
        target = "recommendation" if "구매 담당자" in role else "metadata"
        return AIMessage(content=json.dumps({"delegate_to": target}))

    graph = AgentGraph(
        ExecutionHarness(FixedChatModel(reply=reply), lookup_permissions=permissions),
        reserve_metadata=reservations,
    )
    result = asyncio.run(graph.run(scope, "추천", allowed_handoffs={"recommendation", "metadata"}))
    assert result.reason == "PERMISSION_DENIED" and not reservations.counts


def test_revoked_caller_stops_quotation_before_dispatch():
    scope = buyer()
    backend, permissions = FakeBackend(), FakePermissions(scope)
    roles = permissions.data["actors"]["local-buyer"]
    roles["quotation"] = ["T-26"]

    def reply(messages):
        if "구매 담당자" in messages[0].text:
            return AIMessage(content='{"delegate_to":"quotation"}')
        del roles["buyer"]
        return ask("T-26")

    graph = AgentGraph(
        ExecutionHarness(
            FixedChatModel(reply=reply), backend.tools(), lookup_permissions=permissions
        )
    )
    result = asyncio.run(
        graph.run(scope, "비교", allowed_tools={"T-26"}, allowed_handoffs={"quotation"})
    )
    assert result.path == ("buyer", "quotation")
    assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
    assert not backend.calls and not result.artifacts and result.answer is None


def test_child_cannot_inherit_buyers_line_tool():
    scope = buyer()
    backend, permissions = FakeBackend(), FakePermissions(scope)

    def reply(messages):
        if "구매 담당자" in messages[0].text:
            return AIMessage(content='{"delegate_to":"quotation"}')
        return ask("T-26")

    graph = AgentGraph(
        ExecutionHarness(
            FixedChatModel(reply=reply), backend.tools(), lookup_permissions=permissions
        )
    )
    result = asyncio.run(
        graph.run(scope, "비교", allowed_tools={"T-26"}, allowed_handoffs={"quotation"})
    )
    assert result.path == ("buyer", "quotation")
    assert result.reason == "PERMISSION_DENIED" and not backend.calls


def test_child_losing_role_while_answering_cannot_return_data():
    scope = buyer()
    permissions = FakePermissions(scope)

    def reply(messages):
        if "구매 담당자" in messages[0].text:
            return AIMessage(content='{"delegate_to":"quotation"}')
        del permissions.data["actors"]["local-buyer"]["quotation"]
        return AIMessage(content="private quote")

    graph = AgentGraph(
        ExecutionHarness(FixedChatModel(reply=reply), lookup_permissions=permissions)
    )
    result = asyncio.run(graph.run(scope, "비교", allowed_handoffs={"quotation"}))
    assert result.path == ("buyer", "quotation")
    assert result.reason == "PERMISSION_DENIED" and result.answer is None


@pytest.mark.parametrize("revoked", ["metadata", "recommendation", "T-10"])
def test_reservation_cannot_pass_targets_after_revocation(revoked):
    scope = buyer()
    permissions = FakePermissions(scope)
    reservations = FakeReservations()

    async def reserve(context):
        grant = await reservations(context)
        roles = permissions.data["actors"]["local-buyer"]
        if revoked == "T-10":
            roles["recommendation"].remove("T-10")
        else:
            del roles[revoked]
        return grant

    def reply(messages):
        role = messages[0].text.splitlines()[0]
        if "메타데이터" in role:
            pytest.fail("reservation leaked after revocation")
        target = "recommendation" if "구매 담당자" in role else "metadata"
        return AIMessage(content=json.dumps({"delegate_to": target}))

    graph = AgentGraph(
        ExecutionHarness(FixedChatModel(reply=reply), lookup_permissions=permissions),
        reserve_metadata=reserve,
    )
    result = asyncio.run(graph.run(scope, "추천", allowed_handoffs={"recommendation", "metadata"}))
    assert sum(reservations.counts.values()) == 1
    assert result.path == ("buyer", "recommendation")
    assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
    assert result.answer is None and not result.artifacts


@pytest.fixture
def model_queue(monkeypatch):
    waiting = asyncio.Event()

    class ModelSlots(asyncio.Semaphore):
        async def acquire(self):
            if self.locked():
                waiting.set()
            return await super().acquire()

    slots = ModelSlots(1)

    def middleware(policy):
        instance = ExecutionMiddleware(policy)
        instance._model_slots = slots
        return instance

    monkeypatch.setattr("venfit_agent.harness.runtime.ExecutionMiddleware", middleware)
    return slots, waiting


@pytest.mark.parametrize("change", [None, "metadata", "T-10", "stopped"])
def test_queued_metadata_rechecks_access_before_model_input(model_queue, change):
    slots, waiting = model_queue
    scope = buyer(agent_id="recommendation")
    permissions, reservations = FakePermissions(scope), FakeReservations()
    delivered = []

    async def reserve(context):
        await slots.acquire()  # Hold the only slot until the recipient is queued.
        return await reservations(context)

    def reply(messages):
        if "메타데이터 에이전트" in messages[0].text:
            delivered.append(json.loads(messages[-1].text)["targets"])
            return AIMessage(content="수집 완료")
        if "수집 결과 재검토" in messages[0].text:
            return AIMessage(content="검토 완료")
        return AIMessage(content='{"delegate_to":"metadata"}')

    graph = AgentGraph(
        ExecutionHarness(FixedChatModel(reply=reply), lookup_permissions=permissions),
        reserve_metadata=reserve,
    )

    async def run():
        task = asyncio.create_task(graph.run(scope, "추천", allowed_handoffs={"metadata"}))
        await asyncio.wait_for(waiting.wait(), timeout=3)
        roles = permissions.data["actors"]["local-buyer"]
        if change == "metadata":
            del roles["metadata"]
        elif change == "T-10":
            roles["recommendation"].remove("T-10")
        elif change == "stopped":
            permissions.data["running"] = False
        slots.release()
        return await asyncio.wait_for(task, timeout=3)

    result = asyncio.run(run())
    assert sum(reservations.counts.values()) == 1
    if change is None:
        assert len(delivered) == 1 and result.status == "DONE"
    else:
        assert not delivered
        assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
        assert result.answer is None and not result.artifacts


def test_role_permissions_need_no_tenant_or_actor():
    backend = FakeBackend()
    harness = ExecutionHarness(
        FixedChatModel(reply=briefing), backend.tools(), lookup_permissions=role_permissions
    )
    scope = buyer(tenant_id=None, actor_id=None)
    assert asyncio.run(role_permissions(scope)).tools == set(AGENTS["buyer"].read_tools)
    result = asyncio.run(harness.run(scope, "오늘 할 일", allowed_tools={"T-06"}))
    assert result.status == "DONE" and len(backend.calls) == 1


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (403, ("STOPPED", "PERMISSION_DENIED")),
        (404, ("STOPPED", "PERMISSION_DENIED")),
        (409, ("FAILED", "TOOL_ERROR")),
        (503, ("FAILED", "TOOL_ERROR")),
    ],
)
def test_backend_refusal_hides_what_was_already_read(status, expected):
    @tool("T-06")
    async def first() -> str:
        """먼저 조회에 성공한다."""
        return "회신 1건"

    @tool("T-05")
    async def refused() -> str:
        """그 사이 권한이 회수된 상황을 재현한다."""
        raise ToolError(status, "NOT_FOUND")

    def reply(messages):
        name = "T-05" if isinstance(messages[-1], ToolMessage) else "T-06"
        return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": name}])

    harness = ExecutionHarness(
        FixedChatModel(reply=reply), [first, refused], lookup_permissions=role_permissions
    )
    result = asyncio.run(harness.run(buyer(), "상태", allowed_tools={"T-05", "T-06"}))
    assert (result.status, result.reason) == expected
    assert result.answer is None and result.calls[-1].http_status == status
