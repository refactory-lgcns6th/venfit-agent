"""R-01. Only the service authentication layer can supply an execution scope."""

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from typing import Annotated, Literal, Self

from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from .clients.backend import ToolClient
from .consent import EVENT as CONSENT_EVENT
from .consent import splitter
from .harness import ExecutionHarness, RunContext, RunResult
from .harness.model import chat_model
from .harness.permissions import PermissionDeniedError, role_permissions
from .intake import ASK_EVENT, DRAFT_EVENT, ITEM_EVENT, Intake, change_extractor, extractor
from .intent import classifier, classify
from .log import current_trace
from .orchestration import AgentGraph
from .requester import CHOICE_EVENT, ROUTES, run_turn
from .roles import AgentId
from .service import ApiError, ErrorResponse, verify_caller
from .tools.lookup import requester_tools

logger = logging.getLogger(__name__)

PATH = "/agent/v1/chat"
# 답변 글 뒤에 화면으로 보낼 이벤트
SENT_EVENTS = {CHOICE_EVENT, CONSENT_EVENT, DRAFT_EVENT, ASK_EVENT, ITEM_EVENT}


class ChatTurn(BaseModel, extra="forbid", str_strip_whitespace=True, str_min_length=1):
    task_run_id: str = Field(alias="taskRunId")
    conversation_id: str = Field(alias="conversationId")
    turn_id: str = Field(alias="turnId")
    channel: Literal["REQUESTER", "BUYER"]
    text: str
    # 요청자는 대화에 연결된 초안(아직 빈 초안일 수 있음), 구매 담당자는 품목별 대화의 구매요청
    purchase_request_id: str | None = Field(default=None, alias="purchaseRequestId")
    draft_version_no: int | None = Field(default=None, alias="draftVersionNo", ge=0)
    purchase_request_line_id: str | None = Field(default=None, alias="purchaseRequestLineId")

    @model_validator(mode="after")
    def check_target(self) -> Self:
        pair, other = self.draft_version_no, self.purchase_request_line_id
        if self.channel == "BUYER":
            pair, other = other, pair
        if (self.purchase_request_id is None) != (pair is None) or other is not None:
            raise ValueError(
                "초안은 버전, 품목별 대화는 품목행 ID가 구매요청 ID와 함께 필요합니다."
            )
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
    intake: Intake | None = None


@lru_cache
def _requester(
    client: ToolClient,
) -> tuple[AgentGraph, ExecutionHarness, ExecutionHarness, Intake]:
    model = chat_model()
    harness = ExecutionHarness(model, requester_tools(client), lookup_permissions=role_permissions)
    intake = Intake(
        extractor(model, role_permissions), change_extractor(model, role_permissions), client
    )
    return AgentGraph(harness), classifier(model), splitter(model), intake


def resolve_chat(
    turn: ChatTurn, caller: Annotated[None, Depends(verify_caller)]
) -> ChatExecution | RequesterExecution:
    """호출자를 확인한 뒤에만 불리므로 백엔드가 보낸 값을 그대로 실행 범위로 쓴다."""
    if turn.channel == "BUYER":
        raise ApiError(503, "POLICY_UNAVAILABLE", "구매 담당자 채팅은 아직 지원하지 않습니다.")
    try:
        client = ToolClient.configured()
    except (KeyError, OSError, ValueError) as exc:
        logger.error("도구 API 설정 확인 실패: %s", type(exc).__name__)
        raise ApiError(503, "POLICY_UNAVAILABLE", "도구 API 설정을 확인할 수 없습니다.") from None
    try:
        graph, intents, split, intake = _requester(client)
    except ValueError as exc:
        logger.error("모델 설정 확인 실패: %s", type(exc).__name__)
        raise ApiError(503, "POLICY_UNAVAILABLE", "모델 설정을 확인할 수 없습니다.") from None
    scope = RunContext(
        task_run_id=turn.task_run_id,
        trace_id=current_trace.get(),
        agent_id="requester",
        stage="CHAT",
        channel=turn.channel,
        conversation_id=turn.conversation_id,
        turn_id=turn.turn_id,
        purchase_request_id=turn.purchase_request_id,
    )
    return RequesterExecution(scope, graph, intents, split, intake)


def _event(name: str, **data: object) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _answer(result: RunResult) -> str:
    if result.status == "DONE":
        return result.answer
    if result.reason == "POLICY_UNAVAILABLE":
        return "실행 권한을 확인할 수 없어 요청을 중단했습니다."
    if result.reason in {"LOOKUP_UNAVAILABLE", "LOOKUP_REQUIRED", "LOOKUP_INVALID"}:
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
    save_draft = None
    if execution.intake and turn.draft_version_no:
        save = execution.intake.update if has_draft else execution.intake.save_new
        save_draft = partial(save, scope, turn.draft_version_no)
    gap = ""
    async for result in run_turn(
        graph,
        scope,
        turn.text,
        intents,
        has_draft=has_draft,
        splitter=execution.splitter,
        save_draft=save_draft,
    ):
        yield _event("message.delta", text=gap + _answer(result))
        gap = "\n\n"
        for artifact in result.artifacts:
            if artifact.tool_id in SENT_EVENTS:
                yield _event(artifact.tool_id, **artifact.data)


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
        or turn.purchase_request_line_id not in (None, scope.purchase_request_line_id)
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
