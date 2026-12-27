from collections import Counter
from dataclasses import dataclass, field
from typing import Literal, Self

from pydantic import BaseModel, model_validator

from ..roles import AgentId


class RunContext(
    BaseModel, frozen=True, extra="forbid", str_strip_whitespace=True, str_min_length=1
):
    """Identifiers supplied by the trusted caller, never by the model."""

    tenant_id: str
    actor_id: str
    task_run_id: str
    trace_id: str
    agent_id: AgentId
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


@dataclass(frozen=True)
class CallRecord:
    agent_id: AgentId
    name: str
    status: Literal["OK", "ERROR", "BLOCKED"]
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class ToolArtifact:
    tool_id: str
    data: object = field(repr=False)


@dataclass(frozen=True)
class RunResult:
    scope: RunContext = field(repr=False)
    status: Literal["DONE", "STOPPED", "FAILED"]
    calls: tuple[CallRecord, ...]
    artifacts: tuple[ToolArtifact, ...] = field(repr=False)
    answer: str | None = field(default=None, repr=False)
    reason: str | None = None
    path: tuple[AgentId, ...] = ()


@dataclass
class RunState:
    """One invocation only. Tools receive this through ToolRuntime.context."""

    scope: RunContext = field(repr=False)
    allowed: frozenset[str]
    calls: list[CallRecord] = field(default_factory=list)
    artifacts: list[ToolArtifact] = field(default_factory=list, repr=False)
    repetitions: Counter[tuple[str, str]] = field(default_factory=Counter, repr=False)
    call_ids: set[str] = field(default_factory=set, repr=False)
    path: tuple[AgentId, ...] = ()

    def record(
        self,
        name: str,
        status: Literal["OK", "ERROR", "BLOCKED"],
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        self.calls.append(
            CallRecord(self.scope.agent_id, name, status, input_tokens, output_tokens)
        )
