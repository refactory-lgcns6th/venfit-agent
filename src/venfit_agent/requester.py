"""요청자 경로. 의도는 모델이 고르고, 어디로 보낼지는 이 표가 정한다."""

from collections.abc import Collection
from dataclasses import replace

from .harness import RunContext, RunResult
from .harness.state import ToolArtifact
from .intent import Intent
from .orchestration import AgentGraph
from .roles import AGENTS, AgentId

# 의도: (요청자가 조회할 수 있는 도구, 이어받을 에이전트)
# 섞인 말은 이 순서로 답한다. 조건을 되묻는 요청 접수가 마지막이다.
ROUTES: dict[Intent, tuple[tuple[str, ...], AgentId | None]] = {
    "GENERAL": ((), None),
    "OUT_OF_SCOPE": ((), None),
    "STATUS": (AGENTS["requester"].read_tools, None),
    "NEW_REQUEST": ((), "intake"),
    "DRAFT_UPDATE": ((), "intake"),
}

# 섞인 말에서 경로마다 맡을 부분을 모델에 알리는 표현
SHARES: dict[Intent, str] = {
    "GENERAL": "용어, 규격, 절차를 묻는 일반 질문",
    "OUT_OF_SCOPE": "접수하지 않는 일을 해 달라는 말",
    "STATUS": "이미 낸 요청의 상태를 묻는 말",
    "NEW_REQUEST": "부품이나 소모품을 새로 사 달라는 말",
    "DRAFT_UPDATE": "작성 중인 초안을 고치거나 채우는 말",
}


def _require_lookup(result: RunResult, tools: tuple[str, ...]) -> RunResult:
    """조회에 성공한 답변만 통과시킨다. 조회 내용과 답변이 맞는지는 보지 않는다."""
    looked_up = any(call.name in tools and call.status == "OK" for call in result.calls)
    if result.status != "DONE" or looked_up:
        return result
    return replace(result, status="STOPPED", answer=None, reason="LOOKUP_REQUIRED")


def _candidate_lists(result: RunResult) -> list[list[dict]]:
    """단계 대신 후보를 돌려준 상태 조회마다 그 후보 목록. 못 찾은 조회는 빈 목록이다."""
    data = [artifact.data for artifact in result.artifacts if artifact.tool_id == "T-05"]
    if result.status != "DONE":
        return []
    return [row.get("candidates") or [] for row in data if not row.get("status")]


def _merge(lists: list[list[dict]]) -> list[dict]:
    return list({row["purchaseRequestId"]: row for rows in lists for row in rows}.values())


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


async def run_intent(
    graph: AgentGraph, scope: RunContext, text: str, intent: Intent, *, focus: str = ""
) -> RunResult:
    """의도에 맞는 경로로 실행한다. 상태 질문의 대상이 하나로 정해지지 않으면 되묻는다."""
    tools, handoff = ROUTES[intent]
    if tools and not graph.harness.policy.candidates(scope, tools):
        return RunResult(scope, "STOPPED", (), (), reason="LOOKUP_UNAVAILABLE")
    result = await graph.run(scope, text, allowed_tools=tools, handoff=handoff, focus=focus)
    if not tools:
        return result
    result = _require_lookup(result, tools)
    found = _candidate_lists(result)
    candidates = _merge(found)
    # 한 번이라도 못 찾았으면 모델이 조건을 바꿔 다른 요청을 찾았을 수 있으므로 바로 답하지 않는다.
    if len(candidates) == 1 and [] not in found:
        # ID는 모델이 아니라 도구 결과에서 가져온다. 새 범위의 권한은 실행할 때 다시 확인한다.
        target = {"purchase_request_id": candidates[0]["purchaseRequestId"]}
        scope = scope.model_copy(update={**target, "purchase_request_line_id": None})
        again = await graph.run(
            scope, text, allowed_tools=("T-05",), previous_calls=result.calls, focus=focus
        )
        again = _require_lookup(again, ("T-05",))
        steps = result.steps + again.steps
        result = replace(again, calls=result.calls + again.calls, steps=steps)
        # 두 번째 조회가 후보나 0건으로 끝나도 처음 찾은 한 건은 버리지 않고 함께 보여 준다.
        again_found = _candidate_lists(result)
        found = again_found and found + again_found
    return _ask_target(result, _merge(found)) if found else result


async def run_turn(
    graph: AgentGraph,
    scope: RunContext,
    text: str,
    intents: Collection[Intent],
    *,
    has_draft: bool,
) -> list[RunResult]:
    """섞인 말을 경로별로 한 번씩 처리한다. 한 경로가 중단돼도 나머지 답변은 남긴다."""
    wanted = set(intents)
    if not has_draft and "NEW_REQUEST" in wanted:
        # 초안이 없으면 고칠 대상은 지금 말한 새 요청뿐이다.
        wanted.discard("DRAFT_UPDATE")
    parts: dict[tuple[tuple[str, ...], AgentId | None], list[Intent]] = {}
    for intent, route in ROUTES.items():
        if intent in wanted:
            parts.setdefault(route, []).append(intent)

    def ask(reason: str, answer: str) -> RunResult:
        return RunResult(scope, "DONE", (), (), answer=answer, reason=reason)

    results = []
    for (_, handoff), part in parts.items():
        if handoff == "intake" and "OUT_OF_SCOPE" in wanted:
            # shortcut: 뺄 일을 짚어 주지 않고 다시 말하게 한다. 용역 제외 동의를 만들면 바꾼다.
            answer = (
                "접수할 수 없는 일이 함께 있어 아직 접수하지 않았습니다. "
                "부품·자재만 진행하시려면 해당 품목만 다시 알려 주세요."
            )
            results.append(ask("SCOPE_CONSENT_REQUIRED", answer))
        elif "DRAFT_UPDATE" in part and not has_draft:
            answer = (
                "작성 중인 초안이 없습니다. 새로 요청하시려면 품목과 수량을 알려 주세요. "
                "이미 등록한 요청은 여기에서 고칠 수 없습니다."
            )
            results.append(ask("DRAFT_NOT_FOUND", answer))
        else:
            share = ", ".join(SHARES[intent] for intent in part)
            focus = f"다음 부분만 처리하고 나머지는 언급하지 않는다: {share}"
            # 도구를 여는 경로가 STATUS뿐이라 호출 한도를 경로끼리 합쳐 세지 않는다.
            results.append(
                await run_intent(graph, scope, text, part[0], focus=focus if len(parts) > 1 else "")
            )
    return results
