"""Tool grants are internal, trusted data. They never come from a model or chat body."""

from collections.abc import Awaitable, Callable, Collection

from pydantic import BaseModel

from ..roles import AGENTS
from .state import RunContext

LINE_TOOLS = frozenset({"T-07", "T-26", "T-27", "T-28"})


class RunStoppedError(Exception):
    """Policy rejection before dispatch."""


class PermissionDenied(RunStoppedError):
    """Do not return previously collected data after losing access."""


class ToolGrant(BaseModel, frozen=True, extra="forbid", strict=True):
    scope: RunContext
    running: bool
    tools: frozenset[str]


type PermissionLookup = Callable[[RunContext], Awaitable[ToolGrant | None]]


class ToolPolicy:
    def __init__(self, registered: frozenset[str], lookup: PermissionLookup | None):
        self.registered = registered
        self.lookup = lookup

    async def current(self, scope: RunContext) -> frozenset[str]:
        if self.lookup is None or not scope.stage:
            raise PermissionDenied("POLICY_UNAVAILABLE")
        try:
            grant = await self.lookup(scope)
        except Exception:
            raise PermissionDenied("POLICY_UNAVAILABLE") from None
        if grant is None:
            raise PermissionDenied("PERMISSION_DENIED")
        if not isinstance(grant, ToolGrant):
            raise PermissionDenied("POLICY_UNAVAILABLE")
        if not grant.running or grant.scope != scope:
            raise PermissionDenied("PERMISSION_DENIED")
        return grant.tools

    async def visible(self, scope: RunContext, requested: Collection[str]) -> frozenset[str]:
        candidates = self.registered.intersection(AGENTS[scope.agent_id].read_tools, requested)
        if scope.purchase_request_line_id is None:
            candidates = candidates.difference(LINE_TOOLS)
        if not candidates:
            return candidates
        allowed = candidates.intersection(await self.current(scope))
        if not allowed:
            raise PermissionDenied("PERMISSION_DENIED")
        return allowed

    async def require(self, scope: RunContext, names: Collection[str]) -> None:
        if not set(names).issubset(await self.current(scope)):
            raise PermissionDenied("PERMISSION_DENIED")
