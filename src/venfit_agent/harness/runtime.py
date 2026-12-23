from collections.abc import Collection, Sequence

from langchain.agents import create_agent
from langchain.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from pydantic.alias_generators import to_camel

from .middleware import READ_TOOLS, CallFailure, ExecutionMiddleware, StopRun
from .state import RunContext, RunResult, RunState

LINE_TOOLS = frozenset({"T-07", "T-26", "T-27", "T-28"})
SCOPE_FIELDS = set(RunContext.model_fields) | {to_camel(k) for k in RunContext.model_fields}


class ExecutionHarness:
    """Reuse the compiled graph, never a previous execution's context or messages."""

    def __init__(
        self,
        model: BaseChatModel,
        tools: Sequence[BaseTool] = (),
        *,
        system_prompt: str | None = None,
    ):
        if not isinstance(model, BaseChatModel):
            raise TypeError("초기화한 채팅 모델을 전달해야 합니다.")
        self._names = frozenset(t.name for t in tools)
        if len(self._names) != len(tools):
            raise ValueError("도구 ID는 중복될 수 없습니다.")
        if any(t.return_direct for t in tools):
            raise ValueError("도구 원문을 최종 답변으로 반환할 수 없습니다.")
        for tool in tools:
            schema = tool.tool_call_schema
            if isinstance(schema, dict):
                raise TypeError("도구 인자는 Pydantic 스키마로 정의해야 합니다.")
            if SCOPE_FIELDS.intersection(schema.model_fields):
                raise ValueError("실행 범위는 도구 인자 대신 RunContext로 전달해야 합니다.")
        self._graph = create_agent(
            model=model,
            tools=tools,
            middleware=[ExecutionMiddleware()],
            context_schema=RunState,
            system_prompt=system_prompt,
        )

    async def run(
        self, scope: RunContext, text: str, *, allowed_tools: Collection[str] = ()
    ) -> RunResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("실행할 입력이 필요합니다.")
        allowed = self._names.intersection(READ_TOOLS[scope.agent_id], allowed_tools)
        if scope.purchase_request_line_id is None:
            allowed = allowed.difference(LINE_TOOLS)
        state = RunState(scope, allowed)
        try:
            output = await self._graph.ainvoke(
                {"messages": [{"role": "user", "content": text}]},
                config={"configurable": {"thread_id": scope.thread_id}},
                context=state,
            )
        except (StopRun, CallFailure) as exc:
            status = "STOPPED" if isinstance(exc, StopRun) else "FAILED"
            return RunResult(
                scope, status, tuple(state.calls), tuple(state.artifacts), reason=str(exc)
            )
        return RunResult(
            scope,
            "DONE",
            tuple(state.calls),
            tuple(state.artifacts),
            answer=output["messages"][-1].text,
        )
