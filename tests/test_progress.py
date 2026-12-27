import asyncio

import pytest
from langchain.tools import tool
from langchain_core.messages import AIMessage, ToolMessage

from venfit_agent.harness import ExecutionHarness, RunContext
from venfit_agent.harness.progress import observe
from venfit_agent.orchestration import AgentGraph

from .fakes.backend import FakeReservations, grant_test_tools
from .fakes.chat import FixedChatModel


def scope(agent="buyer"):
    return RunContext(
        tenant_id="demo",
        actor_id="employee",
        task_run_id="run",
        trace_id="trace",
        agent_id=agent,
        stage="DEMO",
        channel="BUYER",
        conversation_id="chat",
        turn_id="turn",
        purchase_request_id="pr-demo",
        purchase_request_line_id="line-10",
    )


def test_graph_reports_live_calls_once_without_content():
    events = []

    @tool("T-06")
    async def briefing() -> str:
        """합성 브리핑 조회."""
        assert events[-1] == {"kind": "tool", "name": "T-06", "state": "start", "ms": 0}
        return "비공개 업무"

    def reply(messages):
        assert events[-1] == {"kind": "model", "name": "fixed", "state": "start", "ms": 0}
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(
                content="비공개 답변",
                usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
            )
        return AIMessage(content="", tool_calls=[{"name": "T-06", "args": {}, "id": "private"}])

    harness = ExecutionHarness(
        FixedChatModel(reply=reply), [briefing], lookup_permissions=grant_test_tools
    )
    with observe(events.append):
        result = asyncio.run(
            AgentGraph(harness).run(scope(), "비공개 질문", allowed_tools={"T-06"})
        )

    assert result.status == "DONE"
    assert [(e["name"], e["state"]) for e in events] == [
        ("fixed", "start"),
        ("fixed", "end"),
        ("T-06", "start"),
        ("T-06", "end"),
        ("fixed", "start"),
        ("fixed", "end"),
    ]
    assert all(isinstance(e["ms"], int) and e["ms"] >= 0 for e in events)
    assert events[-1]["input_tokens"] == 5 and events[-1]["output_tokens"] == 3
    assert "비공개" not in str(events) and "private" not in str(events)


@pytest.mark.parametrize("state", ["end", "blocked", "error"])
def test_reservation_reports_one_pair_even_outside_tool_middleware(state):
    events = []

    async def reserve(run):
        assert events[-1]["state"] == "start" and events[-1]["name"] == "T-10"
        if state == "error":
            raise TimeoutError("private")
        if state == "end":
            return await FakeReservations()(run)

    def reply(messages):
        if messages[-1].text == "추천":
            return AIMessage(content='{"delegate_to":"metadata"}')
        return AIMessage(content="보류")

    harness = ExecutionHarness(FixedChatModel(reply=reply), lookup_permissions=grant_test_tools)
    graph = AgentGraph(harness, reserve_metadata=reserve)
    with observe(events.append):
        result = asyncio.run(
            graph.run(scope("recommendation"), "추천", allowed_delegates={"metadata"})
        )
    assert result.status == {"end": "DONE", "blocked": "STOPPED", "error": "FAILED"}[state]
    assert [e["state"] for e in events if e["kind"] == "tool"] == ["start", state]
    assert len(events) == len(result.calls) * 2
    assert "private" not in str(events)


def test_parallel_listeners_are_isolated_and_restore_the_outer_listener():
    def reply(messages):
        if messages[-1].text == "실패":
            raise TimeoutError("private")
        return AIMessage(content="")

    harness = ExecutionHarness(FixedChatModel(reply=reply))

    async def run(text):
        events = []
        with observe(events.append):
            await harness.run(scope(), text)
        assert "private" not in str(events)
        return [e["state"] for e in events]

    async def check():
        outer = []
        with observe(outer.append):
            assert await asyncio.gather(run("실패"), run("차단")) == [
                ["start", "error"],
                ["start", "blocked"],
            ]
            assert not outer
            with observe(lambda _: 1 / 0):
                result = await harness.run(scope(), "실패")
                assert result.reason == "MODEL_ERROR"
            await harness.run(scope(), "차단")
        await harness.run(scope(), "실패")
        assert [e["state"] for e in outer] == ["start", "blocked"]

    asyncio.run(check())


def test_parallel_tools_report_separate_calls_for_the_same_name(monkeypatch):
    ticks = iter([0, 1, 2, 3, 6, 10, 12, 14])
    monkeypatch.setattr(
        "venfit_agent.harness.progress.monotonic_ns", lambda: next(ticks) * 1_000_000
    )
    events = []
    barrier = asyncio.Barrier(2)

    @tool("T-06")
    async def briefing() -> str:
        """두 호출이 모두 시작된 뒤 응답한다."""
        await asyncio.wait_for(barrier.wait(), timeout=2)
        return "ok"

    def reply(messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="ok")
        return AIMessage(
            content="",
            tool_calls=[{"name": "T-06", "args": {}, "id": str(i)} for i in range(2)],
        )

    harness = ExecutionHarness(
        FixedChatModel(reply=reply), [briefing], lookup_permissions=grant_test_tools
    )
    with observe(events.append):
        result = asyncio.run(harness.run(scope(), "조회", allowed_tools={"T-06"}))

    assert result.status == "DONE"
    tools = [e for e in events if e["name"] == "T-06"]
    assert [e["state"] for e in tools] == ["start", "start", "end", "end"]
    assert sum(e["ms"] for e in tools) == (6 + 10) - (2 + 3)


@pytest.mark.parametrize(
    ("model_id", "expected"), [("local-model", "local-model"), (None, "fixed")]
)
def test_model_label_never_forwards_a_wrapped_model(model_id, expected):
    class Wrapper(FixedChatModel):
        model_id: str | None
        model: dict

    events = []
    model = Wrapper(
        model_id=model_id, model={"private": "data"}, reply=lambda _: AIMessage(content="ok")
    )
    with observe(events.append):
        asyncio.run(ExecutionHarness(model).run(scope(), "조회"))
    assert [e["name"] for e in events] == [expected, expected]
