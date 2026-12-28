"""요청자 경로. 의도는 모델이 고르고, 어디로 보낼지는 이 표가 정한다."""

from dataclasses import replace

from .harness import RunContext, RunResult
from .harness.state import ToolArtifact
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


def _require_lookup(result: RunResult, tools: tuple[str, ...]) -> RunResult:
    """조회에 성공한 답변만 통과시킨다. 조회 내용과 답변이 맞는지는 보지 않는다."""
    looked_up = any(call.name in tools and call.status == "OK" for call in result.calls)
    if result.status != "DONE" or looked_up:
        return result
    return replace(result, status="STOPPED", answer=None, reason="LOOKUP_REQUIRED")


def _candidates(result: RunResult) -> list[dict] | None:
    """상태 조회가 돌려준 후보 전체. 모델이 이어서 하나를 골라 조회했어도 후보가 있으면 돌려준다."""
    data = [artifact.data for artifact in result.artifacts if artifact.tool_id == "T-05"]
    found = [row["candidates"] for row in data if "candidates" in row]
    if result.status != "DONE" or not found:
        return None
    return list({c["purchaseRequestId"]: c for rows in found for c in rows}.values())


def _ask_target(result: RunResult, candidates: list[dict]) -> RunResult:
    """모델의 답변을 버리고 코드가 되묻는다. 후보는 화면의 대상 선택에 쓰도록 근거로 남긴다."""
    if candidates:
        reason = "TARGET_CHOICE"
        question = "해당하는 구매요청이 아래와 같습니다. 어느 건인지 PR 번호로 알려 주세요."
        answer = "\n- ".join([question, *(row["erpPrNo"] or "PR 번호 없음" for row in candidates)])
    else:
        reason = "TARGET_NOT_FOUND"
        # 모델이 조건을 바꿔 다시 조회했을 수 있으므로 요청이 없다고 단정하지 않는다.
        answer = (
            "말씀하신 내용으로는 본인의 구매요청을 찾지 못했습니다. "
            "PR 번호나 품목명을 다시 알려 주세요."
        )
    artifact = ToolArtifact("T-05", {"candidates": candidates})
    return replace(result, answer=answer, reason=reason, artifacts=(artifact,))


async def run_intent(graph: AgentGraph, scope: RunContext, text: str, intent: Intent) -> RunResult:
    """의도에 맞는 경로로 실행한다. 상태 질문의 대상이 하나로 정해지지 않으면 되묻는다."""
    tools, handoff = ROUTES[intent]
    if tools and not graph.harness.policy.candidates(scope, tools):
        return RunResult(scope, "STOPPED", (), (), reason="LOOKUP_UNAVAILABLE")
    result = await graph.run(scope, text, allowed_tools=tools, handoff=handoff)
    if not tools:
        return result
    result = _require_lookup(result, tools)
    candidates = _candidates(result)
    # 한 번이라도 못 찾았으면 모델이 조건을 바꿔 다른 요청을 찾았을 수 있으므로 바로 답하지 않는다.
    missed = ToolArtifact("T-05", {"candidates": []}) in result.artifacts
    if candidates and len(candidates) == 1 and not missed:
        # ID는 모델이 아니라 도구 결과에서 가져온다. 새 범위의 권한은 실행할 때 다시 확인한다.
        target = {"purchase_request_id": candidates[0]["purchaseRequestId"]}
        scope = scope.model_copy(update={**target, "purchase_request_line_id": None})
        again = await graph.run(scope, text, allowed_tools=("T-05",), previous_calls=result.calls)
        again = _require_lookup(again, ("T-05",))
        steps = result.steps + again.steps
        result = replace(again, calls=result.calls + again.calls, steps=steps)
        candidates = _candidates(result)
    return result if candidates is None else _ask_target(result, candidates)
