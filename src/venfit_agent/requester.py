"""요청자 경로. 의도는 모델이 고르고, 어디로 보낼지는 이 표가 정한다."""

from dataclasses import replace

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
    """조회가 필요한 의도는 조회에 성공한 답변만 돌려준다. 조회 내용과 답변이 맞는지는 보지 않는다."""
    tools, handoff = ROUTES[intent]
    if tools and not graph.harness.policy.candidates(scope, tools):
        return RunResult(scope, "STOPPED", (), (), reason="LOOKUP_UNAVAILABLE")
    result = await graph.run(scope, text, allowed_tools=tools, handoff=handoff)
    looked_up = any(call.name in tools and call.status == "OK" for call in result.calls)
    if tools and result.status == "DONE" and not looked_up:
        return replace(result, status="STOPPED", answer=None, reason="LOOKUP_REQUIRED")
    return result
