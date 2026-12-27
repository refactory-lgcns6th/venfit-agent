"""Requester routes. The model names the intent and this table decides where the turn goes."""

from .harness import RunContext, RunResult
from .intent import Intent
from .orchestration import AgentGraph
from .roles import AGENTS, AgentId

# intent: (tools the requester may look up, agent that takes over)
ROUTES: dict[Intent, tuple[tuple[str, ...], AgentId | None]] = {
    "NEW_REQUEST": ((), "intake"),
    "DRAFT_UPDATE": ((), "intake"),
    "STATUS": (AGENTS["requester"].read_tools, None),
    "GENERAL": ((), None),
    "OUT_OF_SCOPE": ((), None),
}


async def run_intent(graph: AgentGraph, scope: RunContext, text: str, intent: Intent) -> RunResult:
    tools, handoff = ROUTES[intent]
    return await graph.run(scope, text, allowed_tools=tools, handoff=handoff)
