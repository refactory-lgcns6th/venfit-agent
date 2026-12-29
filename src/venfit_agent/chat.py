"""R-01. Only the service authentication layer can supply an execution scope."""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import Annotated, Literal, Self

from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from .harness import ExecutionHarness, RunContext, RunResult
from .harness.permissions import PermissionDeniedError
from .intent import classify
from .log import current_trace
from .orchestration import AgentGraph
from .requester import ROUTES, run_turn
from .roles import AgentId
from .service import ApiError, ErrorResponse, verify_caller

PATH = "/agent/v1/chat"


class ChatTurn(BaseModel, extra="forbid", str_strip_whitespace=True, str_min_length=1):
    task_run_id: str = Field(alias="taskRunId")
    conversation_id: str = Field(alias="conversationId")
    turn_id: str = Field(alias="turnId")
    channel: Literal["REQUESTER", "BUYER"]
    text: str
    # 요청자 대화에 연결된 초안. 품목행이 아직 없는 빈 초안일 수 있다.
    purchase_request_id: str | None = Field(default=None, alias="purchaseRequestId")
    draft_version_no: int | None = Field(default=None, alias="draftVersionNo", ge=0)

    @model_validator(mode="after")
    def check_draft(self) -> Self:
        if (self.purchase_request_id is None) != (self.draft_version_no is None):
            raise ValueError("초안은 구매요청 ID와 버전이 모두 필요합니다.")
        return self


@dataclass(frozen=True)
class ChatExecution:
    scope: RunContext
    graph: AgentGraph
    intent_kind: str
    allowed_tools: frozenset[str] = frozenset()
    allowed_handoffs: frozenset[AgentId] = frozenset()

    async def run(self, text: str) -> RunResult:
        return await self.graph.run(
            self.scope,
            text,
            allowed_tools=self.allowed_tools,
            allowed_handoffs=self.allowed_handoffs,
        )


@dataclass(frozen=True)
class RequesterExecution:
    """요청자 채팅. 모델은 의도만 고르고 도구와 위임은 경로 표가 정한다."""

    scope: RunContext
    graph: AgentGraph
    classifier: ExecutionHarness
    splitter: ExecutionHarness


def resolve_chat(
    turn: ChatTurn, caller: Annotated[None, Depends(verify_caller)]
) -> ChatExecution | RequesterExecution:
    # No trusted task_run lookup is configured yet.
    raise ApiError(503, "POLICY_UNAVAILABLE", "실행 권한을 확인할 수 없습니다.")


def _event(name: str, **data: object) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _answer(result: RunResult) -> str:
    if result.status == "DONE":
        return result.answer
    if result.reason == "POLICY_UNAVAILABLE":
        return "실행 권한을 확인할 수 없어 요청을 중단했습니다."
    if result.reason in {"LOOKUP_UNAVAILABLE", "LOOKUP_REQUIRED"}:
        return "조회 결과를 확인하지 못해 답변하지 않았습니다. 잠시 후 다시 시도해 주세요."
    if result.status == "STOPPED" and result.reason != "VALIDATION_FAILED":
        return "허용된 실행 범위를 벗어나 요청을 중단했습니다."
    return "요청 처리에 실패했습니다. 잠시 후 다시 시도해 주세요."


async def _requester_events(
    execution: RequesterExecution, turn: ChatTurn, granted: frozenset[str]
) -> AsyncIterator[str]:
    scope, graph = execution.scope, execution.graph
    # 백엔드는 말을 전달하기 전에 빈 초안을 버전 1로 만들고, 품목을 저장할 때마다 버전을 올린다.
    has_draft = (turn.draft_version_no or 0) > 1
    intents, classified = await classify(
        execution.classifier, scope, turn.text, has_draft=has_draft
    )
    if not intents:
        yield _event("message.delta", text=_answer(classified))
        return
    for intent, (tools, _) in ROUTES.items():
        if intent in intents:
            allowed = bool(graph.harness.policy.candidates(scope, tools) & granted)
            yield _event("intent", intentKind=intent, toolInvocationAllowed=allowed)
    gap = ""
    async for result in run_turn(
        graph, scope, turn.text, intents, has_draft=has_draft, splitter=execution.splitter
    ):
        yield _event("message.delta", text=gap + _answer(result))
        gap = "\n\n"


async def chat(
    turn: ChatTurn,
    execution: Annotated[ChatExecution | RequesterExecution, Depends(resolve_chat)],
):
    # 조회한 실행 범위의 번호가 달라도 이번 요청의 번호로 기록한다.
    scope = execution.scope.model_copy(update={"trace_id": current_trace.get()})
    execution = replace(execution, scope=scope)
    if (
        scope.task_run_id != turn.task_run_id
        or scope.conversation_id != turn.conversation_id
        or scope.turn_id != turn.turn_id
        or scope.channel != turn.channel
        or scope.agent_id != turn.channel.lower()
        or turn.purchase_request_id not in (None, scope.purchase_request_id)
    ):
        raise ApiError(403, "FORBIDDEN", "대화와 실행 범위가 일치하지 않습니다.")

    policy = execution.graph.harness.policy
    try:
        if isinstance(execution, RequesterExecution):
            # 분류도 모델을 부르므로 권한이 없으면 그 전에 거절한다.
            visible = await policy.current(scope)
        else:
            visible = await policy.visible(scope, execution.allowed_tools)
    except PermissionDeniedError as exc:
        if str(exc) == "POLICY_UNAVAILABLE":
            raise ApiError(503, "POLICY_UNAVAILABLE", "실행 권한을 확인할 수 없습니다.") from None
        raise ApiError(403, "FORBIDDEN", "이 요청을 실행할 권한이 없습니다.") from None

    async def stream():
        yield _event("turn.started", turnId=turn.turn_id)
        if isinstance(execution, RequesterExecution):
            async for event in _requester_events(execution, turn, visible):
                yield event
        else:
            yield _event(
                "intent",
                intentKind=execution.intent_kind,
                toolInvocationAllowed=bool(visible),
            )
            yield _event("message.delta", text=_answer(await execution.run(turn.text)))
        yield _event("turn.completed")

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "X-Trace-Id": scope.trace_id,
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


def install_chat(app: FastAPI) -> None:
    app.add_api_route(
        PATH,
        chat,
        methods=["POST"],
        response_class=StreamingResponse,
        responses={
            200: {"content": {"text/event-stream": {}}},
            401: {"model": ErrorResponse, "description": "AUTH_REQUIRED"},
            403: {"model": ErrorResponse, "description": "FORBIDDEN"},
            422: {"model": ErrorResponse, "description": "VALIDATION_FAILED"},
            503: {"model": ErrorResponse, "description": "POLICY_UNAVAILABLE"},
        },
    )
