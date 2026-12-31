import asyncio
from collections.abc import Collection, Sequence
from dataclasses import replace

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel
from pydantic.alias_generators import to_camel

from .middleware import MAX_CONCURRENT_MODELS, CallError, ExecutionMiddleware
from .permissions import PermissionDeniedError, PermissionLookup, RunStoppedError, ToolPolicy
from .state import RunContext, RunResult, RunState

SCOPE_FIELDS = set(RunContext.model_fields) | {to_camel(k) for k in RunContext.model_fields}


class ExecutionHarness:
    """Reuse the compiled graph, never a previous execution's context or messages."""

    def __init__(
        self,
        model: BaseChatModel,
        tools: Sequence[BaseTool] = (),
        *,
        lookup_permissions: PermissionLookup | None = None,
        system_prompt: str | None = None,
        response_format: type[BaseModel] | None = None,
    ):
        if not isinstance(model, BaseChatModel):
            raise TypeError("초기화한 채팅 모델을 전달해야 합니다.")
        names = frozenset(t.name for t in tools)
        if len(names) != len(tools):
            raise ValueError("도구 ID는 중복될 수 없습니다.")
        if any(t.return_direct for t in tools):
            raise ValueError("도구 원문을 최종 답변으로 반환할 수 없습니다.")
        for tool in tools:
            schema = tool.tool_call_schema
            if isinstance(schema, dict):
                raise TypeError("도구 인자는 Pydantic 스키마로 정의해야 합니다.")
            if SCOPE_FIELDS.intersection(schema.model_fields):
                raise ValueError("실행 범위는 도구 인자 대신 RunContext로 전달해야 합니다.")
        self._system_prompt = system_prompt
        # Take one before starting a time limit, so the limit leaves out the wait for a model.
        self.slots = asyncio.Semaphore(MAX_CONCURRENT_MODELS)
        self.policy = ToolPolicy(names, lookup_permissions)
        self._graph = create_agent(
            model=model,
            tools=tools,
            middleware=[ExecutionMiddleware(self.policy)],
            context_schema=RunState,
            response_format=response_format and ProviderStrategy(response_format),
        )

    async def run(
        self, scope: RunContext, text: str, *, allowed_tools: Collection[str] = ()
    ) -> RunResult:
        return await self.run_agent(RunState(scope, frozenset(allowed_tools)), text)

    async def run_agent(self, turn: RunState, text: str, *, instructions: str = "") -> RunResult:
        """Recheck this role's tools while sharing the turn's counters and call records."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("실행할 입력이 필요합니다.")
        scope = turn.scope
        messages = [{"role": "user", "content": text}]
        prompt = "\n".join(filter(None, (instructions, self._system_prompt)))
        if prompt:
            messages.insert(0, {"role": "system", "content": prompt})
        # Narrow this node's tools without changing the parent's grants or shared counters.
        state = replace(turn, path=turn.path or (scope.agent_id,))
        try:
            output = await self._graph.ainvoke(
                {"messages": messages},
                config={"configurable": {"thread_id": scope.thread_id}},
                context=state,
            )
        except (RunStoppedError, CallError) as exc:
            return await self.failure_result(state, exc)
        return RunResult(
            scope,
            "DONE",
            tuple(state.calls),
            tuple(state.artifacts),
            answer=output["messages"][-1].text,
            path=state.path,
        )

    async def failure_result(
        self, state: RunState, error: RunStoppedError | CallError
    ) -> RunResult:
        if state.artifacts and not isinstance(error, PermissionDeniedError):
            try:
                await self.policy.require(state)
            except PermissionDeniedError as denied:
                error = denied
        return RunResult(
            state.scope,
            "STOPPED" if isinstance(error, RunStoppedError) else "FAILED",
            tuple(state.calls),
            () if isinstance(error, PermissionDeniedError) else tuple(state.artifacts),
            reason=str(error),
            path=state.path,
        )
