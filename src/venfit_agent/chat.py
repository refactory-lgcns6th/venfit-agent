"""R-01. Only the service authentication layer can supply an execution scope."""

import json
from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from .harness import RunContext, RunResult
from .harness.permissions import PermissionDeniedError
from .orchestration import AgentGraph
from .roles import AgentId

PATH = "/agent/v1/chat"
Bearer = Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]


class ChatTurn(BaseModel, extra="forbid", str_strip_whitespace=True, str_min_length=1):
    task_run_id: str = Field(alias="taskRunId")
    conversation_id: str = Field(alias="conversationId")
    turn_id: str = Field(alias="turnId")
    channel: Literal["REQUESTER", "BUYER"]
    text: str


@dataclass(frozen=True)
class ChatExecution:
    scope: RunContext
    graph: AgentGraph
    trace_id: str
    intent_kind: str
    allowed_tools: frozenset[str] = frozenset()
    allowed_delegates: frozenset[AgentId] = frozenset()

    async def run(self, text: str) -> RunResult:
        return await self.graph.run(
            self.scope,
            text,
            allowed_tools=self.allowed_tools,
            allowed_delegates=self.allowed_delegates,
        )


class ChatErrorDetail(BaseModel):
    code: str
    message: str
    details: list[object]
    trace_id: str = Field(alias="traceId")


class ChatErrorResponse(BaseModel):
    error: ChatErrorDetail


class ChatError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        self.message = message


def resolve_chat(turn: ChatTurn, credentials: Bearer) -> ChatExecution:
    # No service verifier or trusted task_run lookup is configured yet.
    if not credentials:
        raise ChatError(401, "AUTH_REQUIRED", "서비스 인증이 필요합니다.")
    raise ChatError(503, "POLICY_UNAVAILABLE", "실행 권한을 확인할 수 없습니다.")


def _event(name: str, **data: object) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def chat(turn: ChatTurn, execution: Annotated[ChatExecution, Depends(resolve_chat)]):
    scope = execution.scope
    if (
        scope.task_run_id != turn.task_run_id
        or scope.conversation_id != turn.conversation_id
        or scope.turn_id != turn.turn_id
        or scope.channel != turn.channel
        or scope.agent_id != turn.channel.lower()
    ):
        raise ChatError(403, "FORBIDDEN", "대화와 실행 범위가 일치하지 않습니다.")

    try:
        visible = await execution.graph.harness.policy.visible(scope, execution.allowed_tools)
    except PermissionDeniedError as exc:
        if str(exc) == "POLICY_UNAVAILABLE":
            raise ChatError(503, "POLICY_UNAVAILABLE", "실행 권한을 확인할 수 없습니다.") from None
        raise ChatError(403, "FORBIDDEN", "이 요청을 실행할 권한이 없습니다.") from None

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
            "X-Trace-Id": execution.trace_id,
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
            401: {"model": ChatErrorResponse, "description": "AUTH_REQUIRED"},
            403: {"model": ChatErrorResponse, "description": "FORBIDDEN"},
            422: {"model": ChatErrorResponse, "description": "VALIDATION_FAILED"},
            503: {"model": ChatErrorResponse, "description": "POLICY_UNAVAILABLE"},
        },
    )

    @app.exception_handler(ChatError)
    async def chat_error(request: Request, error: ChatError):
        trace_id = uuid4().hex
        body = ChatErrorResponse(
            error=ChatErrorDetail(
                code=error.code, message=error.message, details=[], traceId=trace_id
            )
        )
        return JSONResponse(
            body.model_dump(by_alias=True),
            status_code=error.status,
            headers={"X-Trace-Id": trace_id},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        if request.url.path != PATH:
            return await request_validation_exception_handler(request, error)
        # Do not echo raw prompts, credentials or unknown fields to the caller.
        return await chat_error(
            request, ChatError(422, "VALIDATION_FAILED", "채팅 입력을 확인해 주세요.")
        )
