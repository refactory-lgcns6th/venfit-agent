from collections import Counter
from dataclasses import dataclass, field
from typing import Literal, Self

from pydantic import BaseModel, model_validator

from ..roles import AgentId


class RunContext(
    BaseModel, frozen=True, extra="forbid", str_strip_whitespace=True, str_min_length=1
):
    """Identifiers supplied by the trusted caller, never by the model."""

    # 백엔드는 고객사와 직원 번호를 넘기지 않는다. 필요한 곳에서는 task_run_id로 찾는다.
    tenant_id: str | None = None
    actor_id: str | None = None
    task_run_id: str
    trace_id: str
    # handoff is the ERP transfer workflow. Code runs it, so it has no role in AGENTS.
    agent_id: AgentId | Literal["handoff"]
    stage: str | None = None
    channel: Literal["REQUESTER", "BUYER"] | None = None
    conversation_id: str | None = None
    turn_id: str | None = None
    purchase_request_id: str | None = None
    purchase_request_line_id: str | None = None

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        chat = (self.conversation_id, self.turn_id, self.channel)
        if any(chat) and not all(chat):
            raise ValueError("채팅은 대화 ID, 턴 ID, 채널이 모두 필요합니다.")
        if not self.channel and self.agent_id in {"buyer", "requester"}:
            raise ValueError("오케스트레이터 실행에는 채팅 정보가 필요합니다.")
        if self.channel:
            requester_side = self.agent_id in {"requester", "intake"}
            if requester_side != (self.channel == "REQUESTER"):
                raise ValueError("에이전트와 채널이 일치해야 합니다.")
        if self.purchase_request_line_id and not self.purchase_request_id:
            raise ValueError("품목행을 지정하려면 구매요청 ID가 필요합니다.")
        return self

    def same_run(self, other: Self) -> bool:
        # trace_id is for finding logs, not a permission condition.
        return self == other.model_copy(update={"trace_id": self.trace_id})

    @property
    def thread_id(self) -> str:
        return self.conversation_id or self.task_run_id


class ToolError(Exception):
    """Backend failure. Callers branch on code because one HTTP status covers several cases."""

    def __init__(self, status, code=None, trace_id=None, details=None):
        super().__init__(f"{status} {code}")
        self.status = status
        self.code = code
        self.trace_id = trace_id
        # 거절된 항목 이름. 업무 내용이 섞일 수 있어 로그에는 남기지 않는다.
        self.details = details


@dataclass(frozen=True)
class CallRecord:
    """One model or tool call, or one agent step. Never holds prompts, arguments or results."""

    agent_id: AgentId
    name: str
    status: Literal["OK", "ERROR", "BLOCKED"]
    span_id: str
    start_ns: int
    end_ns: int
    parent_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    model_id: str | None = None
    http_status: int | None = None
    error_code: str | None = None


@dataclass(frozen=True)
class ToolArtifact:
    tool_id: str
    data: object = field(repr=False)
    args: dict[str, object] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class RunResult:
    scope: RunContext = field(repr=False)
    status: Literal["DONE", "STOPPED", "FAILED"]
    calls: tuple[CallRecord, ...]
    artifacts: tuple[ToolArtifact, ...] = field(repr=False)
    answer: str | None = field(default=None, repr=False)
    reason: str | None = None
    path: tuple[AgentId, ...] = ()
    steps: tuple[CallRecord, ...] = ()


@dataclass
class RunState:
    """One invocation only. Tools receive this through ToolRuntime.context.

    LangGraph의 State(노드끼리 주고받는 데이터)가 아니라 context로 전달하는 실행 기록이다.
    """

    scope: RunContext = field(repr=False)
    allowed: frozenset[str]
    calls: list[CallRecord] = field(default_factory=list)
    artifacts: list[ToolArtifact] = field(default_factory=list, repr=False)
    repetitions: Counter[tuple[str, str]] = field(default_factory=Counter, repr=False)
    call_ids: set[str] = field(default_factory=set, repr=False)
    # Calls counted by tools with their own limit. call_ids also holds calls that have not started.
    lookups: set[str] = field(default_factory=set, repr=False)
    path: tuple[AgentId, ...] = ()
    steps: list[CallRecord] = field(default_factory=list)
    step_id: str | None = None
