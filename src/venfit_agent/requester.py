"""요청자 경로. 의도는 모델이 고르고, 어디로 보낼지는 이 표가 정한다."""

from .harness import RunContext, RunResult
from .intent import Intent
from .orchestration import AgentGraph
from .roles import AGENTS, AgentId

# 의도: (요청자가 조회할 수 있는 도구, 이어받을 에이전트)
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
