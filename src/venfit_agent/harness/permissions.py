"""Tool grants are internal, trusted data. They never come from a model or chat body."""

from collections.abc import Awaitable, Callable, Collection

from pydantic import BaseModel

from ..roles import AGENTS, AgentId
from .state import RunContext, RunState

LINE_TOOLS = frozenset({"T-07", "T-26", "T-27", "T-28"})


class RunStoppedError(Exception):
    """Policy rejection before dispatch."""


class PermissionDeniedError(RunStoppedError):
    """Do not return previously collected data after losing access."""


class ToolGrant(BaseModel, frozen=True, extra="forbid", strict=True):
    scope: RunContext
    running: bool
    tools: frozenset[str]


type PermissionLookup = Callable[[RunContext], Awaitable[ToolGrant | None]]


async def role_permissions(scope: RunContext) -> ToolGrant:
    """역할 표의 도구를 모두 연다. 실행 상태와 직원의 현재 권한은 도구를 부를 때마다 백엔드가 확인한다."""
    tools = frozenset(AGENTS[scope.agent_id].read_tools)
    return ToolGrant(scope=scope, running=True, tools=tools)


class ToolPolicy:
    def __init__(self, registered: frozenset[str], lookup: PermissionLookup | None):
        self.registered = registered
        self.lookup = lookup

    async def current(self, scope: RunContext) -> frozenset[str]:
        if self.lookup is None or not scope.stage:
            raise PermissionDeniedError("POLICY_UNAVAILABLE")
        try:
            grant = await self.lookup(scope)
        except Exception:
            raise PermissionDeniedError("POLICY_UNAVAILABLE") from None
        if grant is None:
            raise PermissionDeniedError("PERMISSION_DENIED")
        if not isinstance(grant, ToolGrant):
            raise PermissionDeniedError("POLICY_UNAVAILABLE")
        if not grant.running or not grant.scope.same_run(scope):
            raise PermissionDeniedError("PERMISSION_DENIED")
        return grant.tools

    def candidates(self, scope: RunContext, requested: Collection[str]) -> frozenset[str]:
        """권한을 조회하기 전에 등록 여부, 역할, 품목행만으로 좁힌 도구."""
        if not requested:  # A code workflow has no role to look up.
            return frozenset()
        candidates = self.registered.intersection(AGENTS[scope.agent_id].read_tools, requested)
        if scope.purchase_request_line_id is None:
            candidates = candidates.difference(LINE_TOOLS)
        return candidates

    async def visible(self, scope: RunContext, requested: Collection[str]) -> frozenset[str]:
        candidates = self.candidates(scope, requested)
        if not candidates:
            return candidates
        allowed = candidates.intersection(await self.current(scope))
        if not allowed:
            raise PermissionDeniedError("PERMISSION_DENIED")
        return allowed

    async def require(
        self, state: RunState, names: Collection[str] = (), *, target: AgentId | None = None
    ) -> None:
        """Check every participant, including callers that handed off without using a tool."""
        required: dict[AgentId, set[str]] = {role: set() for role in state.path}
        required.setdefault(state.scope.agent_id, set()).update(names)
        if target:
            required.setdefault(target, set())
        for call in state.calls:
            if call.status == "OK" and call.name != "model":
                required.setdefault(call.agent_id, set()).add(call.name)
        for role, tools in required.items():
            scope = state.scope.model_copy(update={"agent_id": role})
            if not tools.issubset(await self.current(scope)):
                raise PermissionDeniedError("PERMISSION_DENIED")
