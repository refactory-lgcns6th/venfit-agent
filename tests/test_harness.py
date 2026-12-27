import asyncio

import pytest
from langchain.tools import tool
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError, create_model

from venfit_agent.harness import ExecutionHarness, RunContext

from .fakes.backend import FakeBackend, grant_test_tools
from .fakes.chat import FixedChatModel


def buyer(**changes):
    fields = dict(
        tenant_id="tenant-demo",
        actor_id="employee-demo",
        task_run_id="run-1",
        trace_id="trace",
        stage="DEMO",
        agent_id="buyer",
        channel="BUYER",
        conversation_id="conversation-1",
        turn_id="turn-1",
    )
    return RunContext(**(fields | changes))


def ask_tool(name, call_id="call-1", **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def test_partial_briefing_uses_one_authorized_tool_and_preserves_evidence():
    backend = FakeBackend()
    scope = buyer()

    def reply(messages):
        if isinstance(messages[-1], ToolMessage):
            assert "APPROVAL_PENDING" in messages[-1].content
            return AIMessage(content="회신 1건, 승인 목록 미확인")
        return ask_tool("T-06")

    harness = ExecutionHarness(
        FixedChatModel(reply=reply), backend.tools(), lookup_permissions=grant_test_tools
    )
    result = asyncio.run(harness.run(scope, "오늘 할 일 보여줘", allowed_tools={"T-06"}))

    assert backend.calls == [("T-06", scope)]
    assert result.status == "DONE"
    assert result.answer == "회신 1건, 승인 목록 미확인"
    assert result.artifacts[0].data["meta"]["partial"] is True
    assert [call.name for call in result.calls] == ["model", "T-06", "model"]
    assert result.scope.thread_id == "conversation-1"
    assert "회신" not in repr(result)


def test_background_run_uses_task_id_and_does_not_need_chat_fields():
    scope = RunContext(
        tenant_id="tenant-demo",
        actor_id="service",
        task_run_id="automatic-1",
        trace_id="trace",
        agent_id="recommendation",
        purchase_request_id="pr-demo",
        purchase_request_line_id="line-10",
    )
    assert scope.thread_id == "automatic-1"
    model = FixedChatModel(reply=lambda _: AIMessage(content="ok"))
    result = asyncio.run(ExecutionHarness(model).run(scope, "합성 업무"))
    assert result.status == "DONE"
    assert result.scope == scope


@pytest.mark.parametrize(
    "changes",
    [
        {"turn_id": None},
        {"conversation_id": None},
        {"channel": "REQUESTER"},
        {"channel": "REQUESTER", "agent_id": "quotation"},
        {"actor_id": " "},
        {"task_run_id": ""},
        {"purchase_request_line_id": "line-10"},
        {"agent_id": "unknown"},
    ],
)
def test_invalid_scope_is_rejected(changes):
    with pytest.raises(ValidationError):
        buyer(**changes)


@pytest.mark.parametrize(
    "name", ["T-06", "T-03", "T-24", "T-33", "T-34", "U-054", "U-017", "U-096", "U-131"]
)
def test_no_tool_is_available_by_default(name):
    backend = FakeBackend()
    model = FixedChatModel(reply=lambda _: ask_tool(name))
    result = asyncio.run(ExecutionHarness(model, backend.tools()).run(buyer(), "일반 질문"))
    assert (result.status, result.reason) == ("STOPPED", "TOOL_NOT_ALLOWED")
    assert result.answer is None
    assert not backend.calls


def test_requester_cannot_use_buyer_tool_even_if_caller_enables_it():
    backend = FakeBackend()
    model = FixedChatModel(reply=lambda _: ask_tool("T-06"))
    scope = buyer(agent_id="requester", channel="REQUESTER")
    harness = ExecutionHarness(model, backend.tools())
    result = asyncio.run(harness.run(scope, "브리핑", allowed_tools={"T-06"}))
    assert result.reason == "TOOL_NOT_ALLOWED"
    assert not backend.calls


def test_invalid_batch_is_rejected_before_any_tool_runs():
    backend = FakeBackend()
    batch = AIMessage(
        content="",
        tool_calls=[
            {"name": "T-06", "args": {}, "id": "a"},
            {"name": "U-054", "args": {}, "id": "b"},
        ],
    )
    harness = ExecutionHarness(
        FixedChatModel(reply=lambda _: batch), backend.tools(), lookup_permissions=grant_test_tools
    )
    result = asyncio.run(harness.run(buyer(), "요청", allowed_tools={"T-06", "U-054"}))
    assert result.reason == "TOOL_NOT_ALLOWED"
    assert not backend.calls


@pytest.mark.parametrize("key", ["runtime", "tenant_id", "purchaseRequestLineId", "stage"])
def test_model_cannot_supply_its_own_execution_context(key):
    backend = FakeBackend()
    model = FixedChatModel(reply=lambda _: ask_tool("T-06", **{key: "other"}))
    harness = ExecutionHarness(model, backend.tools(), lookup_permissions=grant_test_tools)
    result = asyncio.run(harness.run(buyer(), "브리핑", allowed_tools={"T-06"}))
    assert (result.status, result.reason) == ("STOPPED", "VALIDATION_FAILED")
    assert not backend.calls


def test_concurrent_runs_isolate_messages_artifacts_and_failures():
    backend = FakeBackend()

    def reply(messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content=messages[0].content + " " + messages[-1].content)
        return ask_tool("T-26")

    harness = ExecutionHarness(
        FixedChatModel(reply=reply), backend.tools(), lookup_permissions=grant_test_tools
    )

    async def run_line(line_id):
        scope = buyer(
            task_run_id=f"run-{line_id}",
            conversation_id=f"conversation-{line_id}",
            purchase_request_id="pr-demo",
            purchase_request_line_id=line_id,
        )
        return await harness.run(scope, f"질문 {line_id}", allowed_tools={"T-26"})

    async def gather():
        return await asyncio.gather(*(run_line(line) for line in ("10", "20", "unavailable")))

    first, second, failed = asyncio.run(gather())
    assert first.answer == "질문 10 10: 기록 없음"
    assert second.answer == "질문 20 20: 기록 없음"
    assert first.artifacts[0].data is not second.artifacts[0].data
    assert (failed.status, failed.reason) == ("FAILED", "TOOL_ERROR")
    assert failed.answer is None and not failed.artifacts
    assert [call.status for call in failed.calls] == ["OK", "ERROR"]
    assert "private" not in repr(failed)
    assert len(backend.calls) == 3


def test_fourth_identical_call_stops_and_preserves_successful_results():
    backend = FakeBackend()
    model = FixedChatModel(reply=lambda messages: ask_tool("T-06", str(len(messages))))
    harness = ExecutionHarness(model, backend.tools(), lookup_permissions=grant_test_tools)
    result = asyncio.run(harness.run(buyer(), "브리핑", allowed_tools={"T-06"}))
    assert (result.status, result.reason) == ("STOPPED", "REPEATED_CALL")
    assert len(backend.calls) == len(result.artifacts) == 3


@pytest.mark.parametrize(
    ("last_args", "expected_calls"),
    [({}, 0), ({"evalRunId": None}, 0), ({"evalRunId": "eval-2"}, 4)],
)
def test_batch_counts_omitted_and_explicit_defaults_together(last_args, expected_calls):
    calls = []
    schema = create_model("RecommendationInput", evalRunId=(str | None, None))

    @tool("T-28", args_schema=schema)
    def recommendation(**kwargs):
        """품목행의 추천 결과 조회."""
        calls.append(kwargs.get("evalRunId"))
        return "ok"

    def reply(messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="완료")
        return AIMessage(
            content="",
            tool_calls=[
                {"name": "T-28", "args": args, "id": str(i)}
                for i, args in enumerate([{}, {}, {}, last_args])
            ],
        )

    scope = buyer(purchase_request_id="pr-demo", purchase_request_line_id="line-10")
    harness = ExecutionHarness(
        FixedChatModel(reply=reply), [recommendation], lookup_permissions=grant_test_tools
    )
    result = asyncio.run(harness.run(scope, "추천 조회", allowed_tools={"T-28"}))
    assert len(calls) == expected_calls
    if expected_calls:
        assert result.status == "DONE" and calls.count("eval-2") == 1
    else:
        assert (result.status, result.reason) == ("STOPPED", "REPEATED_CALL")


def test_model_failure_is_not_exposed_as_an_answer():
    def fail(_):
        raise TimeoutError("private model details")

    harness = ExecutionHarness(FixedChatModel(reply=fail))
    result = asyncio.run(harness.run(buyer(), "입력 원문"))
    assert (result.status, result.reason) == ("FAILED", "MODEL_ERROR")
    assert result.answer is None and result.calls[0].status == "ERROR"
    assert "private" not in repr(result) and "입력 원문" not in repr(result)


@pytest.mark.parametrize(
    ("agent", "channel", "name"),
    [
        ("buyer", "BUYER", "T-26"),
        ("buyer", "BUYER", "T-28"),
        ("intake", "REQUESTER", "T-27"),
        ("recommendation", "BUYER", "T-07"),
    ],
)
def test_missing_line_cannot_query_line_tools(agent, channel, name):
    @tool(name)
    def read_line():
        """품목행 단위 조회."""
        pytest.fail("called a line tool without a line")

    scope = buyer(agent_id=agent, channel=channel, purchase_request_id="pr-demo")
    harness = ExecutionHarness(FixedChatModel(reply=lambda _: ask_tool(name)), [read_line])
    result = asyncio.run(harness.run(scope, "조회", allowed_tools={name}))
    assert (result.status, result.reason) == ("STOPPED", "TOOL_NOT_ALLOWED")


@pytest.mark.parametrize("field", ["purchaseRequestLineId", "purchase_request_line_id"])
def test_tool_schema_must_not_expose_trusted_identifiers_to_the_model(field):
    schema = create_model("UnsafeInput", **{field: (str, ...)})

    @tool("T-26", args_schema=schema)
    def unsafe_read(**kwargs) -> str:
        """품목행 기록 조회."""
        return kwargs[field]

    model = FixedChatModel(reply=lambda _: AIMessage(content="ok"))
    with pytest.raises(ValueError, match="RunContext"):
        ExecutionHarness(model, [unsafe_read])


def test_external_action_is_rejected_even_when_accidentally_registered():
    calls = []

    @tool("U-054")
    def send_mail():
        """금지 동작을 검출한다."""
        calls.append("send")

    model = FixedChatModel(reply=lambda _: ask_tool("U-054"))
    harness = ExecutionHarness(model, [send_mail])
    result = asyncio.run(harness.run(buyer(), "발송", allowed_tools={"U-054"}))
    assert result.reason == "TOOL_NOT_ALLOWED"
    assert not calls


def test_tool_budget_is_shared_across_model_rounds():
    calls = []

    @tool("T-23")
    def search(cursor: str) -> str:
        """지난 대화 검색."""
        calls.append(cursor)
        return "next"

    def reply(messages):
        index = str(len(messages))
        return ask_tool("T-23", index, cursor=index)

    harness = ExecutionHarness(
        FixedChatModel(reply=reply), [search], lookup_permissions=grant_test_tools
    )
    result = asyncio.run(harness.run(buyer(), "지난 대화", allowed_tools={"T-23"}))
    assert (result.status, result.reason) == ("STOPPED", "TOOL_CALL_LIMIT")
    assert len(calls) == 12


def test_duplicate_call_id_stops_before_second_execution():
    backend = FakeBackend()
    model = FixedChatModel(reply=lambda _: ask_tool("T-06"))
    harness = ExecutionHarness(model, backend.tools(), lookup_permissions=grant_test_tools)
    result = asyncio.run(harness.run(buyer(), "브리핑", allowed_tools={"T-06"}))
    assert result.reason == "VALIDATION_FAILED"
    assert len(backend.calls) == 1


def test_no_answer_is_not_a_success():
    harness = ExecutionHarness(FixedChatModel(reply=lambda _: AIMessage(content="  ")))
    result = asyncio.run(harness.run(buyer(), "질문"))
    assert (result.status, result.reason) == ("STOPPED", "VALIDATION_FAILED")


def test_blocked_model_output_still_counts_known_tokens():
    def reply(_):
        message = ask_tool("U-017")
        message.usage_metadata = {"input_tokens": 7, "output_tokens": 4, "total_tokens": 11}
        return message

    result = asyncio.run(ExecutionHarness(FixedChatModel(reply=reply)).run(buyer(), "등록"))
    assert result.calls[0].status == "BLOCKED"
    assert (result.calls[0].input_tokens, result.calls[0].output_tokens) == (7, 4)


def test_duplicate_tool_names_and_direct_tool_outputs_cannot_bypass_the_model_guard():
    model = FixedChatModel(reply=lambda _: AIMessage(content="ok"))
    tools = FakeBackend().tools()
    with pytest.raises(ValueError):
        ExecutionHarness(model, [tools[0], tools[0]])
    tools[0].return_direct = True
    with pytest.raises(ValueError):
        ExecutionHarness(model, tools)


def test_text_is_required_before_calling_the_model():
    model = FixedChatModel(reply=lambda _: pytest.fail("blank input reached the model"))
    with pytest.raises(ValueError):
        asyncio.run(ExecutionHarness(model).run(buyer(), "  "))


def test_concurrent_model_limit_and_per_run_token_records():
    from langchain_core.outputs import ChatGeneration, ChatResult

    active = peak = 0
    slots_full = asyncio.Event()

    class ConcurrentModel(FixedChatModel):
        async def _agenerate(self, messages, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == 3:
                slots_full.set()
            await asyncio.wait_for(slots_full.wait(), timeout=3)
            active -= 1
            message = AIMessage(
                content=messages[0].content,
                usage_metadata={"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

    harness = ExecutionHarness(ConcurrentModel(reply=lambda _: pytest.fail("sync call")))

    async def run_many():
        return await asyncio.gather(
            *(
                harness.run(buyer(task_run_id=f"run-{i}", turn_id=f"turn-{i}"), str(i))
                for i in range(6)
            )
        )

    results = asyncio.run(run_many())
    assert [result.answer for result in results] == list("012345")
    assert peak == 3
    assert all(len(result.calls) == 1 and result.calls[0].input_tokens == 3 for result in results)
