"""R-01. Only the service authentication layer can supply an execution scope."""

import json
from dataclasses import dataclass, replace
from typing import Annotated, Literal, Self

from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from .harness import RunContext, RunResult
from .harness.permissions import PermissionDeniedError
from .log import current_trace
from .orchestration import AgentGraph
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


def resolve_chat(turn: ChatTurn, caller: Annotated[None, Depends(verify_caller)]) -> ChatExecution:
    # No trusted task_run lookup is configured yet.
    raise ApiError(503, "POLICY_UNAVAILABLE", "실행 권한을 확인할 수 없습니다.")


def _event(name: str, **data: object) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def chat(turn: ChatTurn, execution: Annotated[ChatExecution, Depends(resolve_chat)]):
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

    try:
        visible = await execution.graph.harness.policy.visible(scope, execution.allowed_tools)
    except PermissionDeniedError as exc:
        if str(exc) == "POLICY_UNAVAILABLE":
            raise ApiError(503, "POLICY_UNAVAILABLE", "실행 권한을 확인할 수 없습니다.") from None
        raise ApiError(403, "FORBIDDEN", "이 요청을 실행할 권한이 없습니다.") from None

    async def stream():
        yield _event("turn.started", turnId=turn.turn_id)
        yield _event(
            "intent",
            intentKind=execution.intent_kind,
            toolInvocationAllowed=bool(visible),
        )
        result = await execution.run(turn.text)
        if result.status == "DONE":
            answer = result.answer
        elif result.reason == "POLICY_UNAVAILABLE":
            answer = "실행 권한을 확인할 수 없어 요청을 중단했습니다."
        elif result.status == "STOPPED":
            answer = "허용된 실행 범위를 벗어나 요청을 중단했습니다."
        else:
            answer = "요청 처리에 실패했습니다. 잠시 후 다시 시도해 주세요."
        yield _event("message.delta", text=answer)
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
