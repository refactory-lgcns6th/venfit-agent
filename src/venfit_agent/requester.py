"""요청자 경로. 의도는 모델이 고르고, 어디로 보낼지는 이 표가 정한다."""

import logging
import re
from collections.abc import AsyncIterator, Collection
from dataclasses import replace

from .consent import check_scope
from .harness import ExecutionHarness, RunContext, RunResult
from .harness.state import ToolArtifact
from .intent import Intent
from .orchestration import AgentGraph
from .roles import AGENTS, AgentId

logger = logging.getLogger(__name__)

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
    "GENERAL": "용어, 규격, 절차를 묻는 말과 업무와 상관없는 말",
    "OUT_OF_SCOPE": "접수하지 않는 일을 해 달라는 말",
    "STATUS": "이미 낸 요청의 상태를 묻거나 지난 요청과 대화를 찾는 말",
    "NEW_REQUEST": "부품이나 소모품을 새로 사 달라는 말",
    "DRAFT_UPDATE": "초안을 고치거나 채우거나 취소하거나 등록하려는 말",
}

TARGET_FOCUS = (
    "이번에 답할 구매요청은 {}이다. 이미 찾아 두었으므로 검색 조건 없이 조회한다. "
    "다른 구매요청은 조회하거나 언급하지 않는다."
)

# shortcut: 접수 모델이 저장한 것처럼 답할 수 있어 코드가 붙인다. T-03으로 초안을 저장하면 지운다.
NOT_SAVED = "아직 초안에 저장되지 않았습니다. 채팅으로 저장하는 기능은 준비 중입니다."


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
        names = (row["erpPrNo"] or row.get("itemName") or "PR 번호 없음" for row in candidates)
        answer = "\n- ".join([question, *names])
    else:
        reason = "TARGET_NOT_FOUND"
        # 모델이 조건을 바꿔 다시 조회했을 수 있으므로 요청이 없다고 단정하지 않는다.
        answer = (
            "말씀하신 내용으로는 본인의 구매요청을 찾지 못했습니다. "
            "PR 번호나 품목명을 다시 알려 주세요."
        )
    artifact = ToolArtifact("T-05", {"candidates": candidates})
    return replace(result, answer=answer, reason=reason, artifacts=(artifact,))


def _said(text: str, number: str | None) -> bool:
    """요청자가 PR 번호를 그대로 말했는지. 다른 번호의 일부는 세지 않는다."""
    whole = rf"(?<![0-9A-Za-z]){re.escape(number or '')}(?![0-9A-Za-z])"
    return bool(number and re.search(whole, text, re.IGNORECASE))


def _split_targets(
    result: RunResult, text: str
) -> tuple[dict[str, tuple[dict, str]], list[dict], list[str]]:
    """답할 구매요청과 그 표시 이름, 되물을 후보, 찾지 못한 검색 조건을 나눈다."""
    clear, unclear, missed = {}, [], []
    for artifact in result.artifacts:
        if artifact.tool_id != "T-05":
            continue
        number, item = artifact.args.get("erp_pr_no"), artifact.args.get("item_name")
        if not artifact.data.get("status"):
            rows = _merge([artifact.data.get("candidates") or []])
        elif number or item:
            # 진행 상태에는 PR 번호가 없어 찾을 때 쓴 조건으로 대신 표시한다.
            target = result.scope.purchase_request_id
            rows = [{"purchaseRequestId": target, "erpPrNo": number, "itemName": item}]
        else:
            continue  # 조건 없이 조회한 지금의 구매요청은 요청자가 말한 건인지 알 수 없다.
        if not rows:
            missed.append(number or item or "지금 구매요청")
        elif len(rows) > 1:
            unclear.append(rows)
        elif rows[0]["erpPrNo"] or rows[0]["purchaseRequestId"] not in clear:
            clear[rows[0]["purchaseRequestId"]] = (
                rows[0],
                rows[0]["erpPrNo"] or item or "PR 번호 없음",
            )
    # 여러 후보를 봤거나 찾지 못한 뒤에는 모델이 고르거나 조건을 바꾼 것일 수 있다.
    # 그래서 요청자가 PR 번호를 직접 말한 건만 답하고 나머지는 되묻는다.
    doubtful = _merge([[row for row, _ in clear.values()] if missed else [], *unclear])
    for row in doubtful:
        if not _said(text, row["erpPrNo"]):
            clear.pop(row["purchaseRequestId"], None)
    unclear = [row for row in doubtful if row["purchaseRequestId"] not in clear]
    # 조건을 바꿔 다시 찾아 답한 번호는 못 찾았다고 하지 않는다.
    answered = {label.casefold() for _, label in clear.values()}
    missed = [term for term in dict.fromkeys(missed) if term.casefold() not in answered]
    return clear, unclear, missed


async def run_intent(
    graph: AgentGraph, scope: RunContext, text: str, intent: Intent, *, focus: str = ""
) -> list[RunResult]:
    """의도에 맞는 경로로 실행한다. 상태 질문은 구매요청마다 따로 답하고, 정해지지 않은 건만 되묻는다."""
    tools, handoff = ROUTES[intent]
    if tools and not graph.harness.policy.candidates(scope, tools):
        return [RunResult(scope, "STOPPED", (), (), reason="LOOKUP_UNAVAILABLE")]
    first = await graph.run(scope, text, allowed_tools=tools, handoff=handoff, focus=focus)
    if not tools:
        return [first]
    first = _require_lookup(first, tools)
    if not _candidate_lists(first):
        return [first]
    clear, unclear, missed = _split_targets(first, text)
    results, previous = [], first.calls
    for target, (row, label) in clear.items():
        # ID는 모델이 아니라 도구 결과에서 가져온다. 새 범위의 권한은 실행할 때 다시 확인한다.
        update = {"purchase_request_id": target, "purchase_request_line_id": None}
        same = target == scope.purchase_request_id
        result = await graph.run(
            scope if same else scope.model_copy(update=update),
            text,
            allowed_tools=("T-05",),
            previous_calls=previous,
            focus="\n".join(filter(None, (focus, TARGET_FOCUS.format(label)))),
        )
        previous += result.calls
        result = _require_lookup(result, ("T-05",))
        if again := _candidate_lists(result):
            # 다시 조회한 결과가 후보나 0건으로 끝나도 처음 찾은 한 건은 함께 보여 준다.
            result = _ask_target(result, _merge([[row], *again]))
        elif result.answer:
            result = replace(result, answer=f"[{label}]\n{result.answer}")
        results.append(result)
    rest = replace(first, calls=(), steps=())
    if unclear:
        results.append(_ask_target(rest, unclear))
    if missed and (clear or not unclear):
        result = _ask_target(rest, [])
        if clear:
            # 답한 건과 헷갈리지 않게 무엇을 찾지 못했는지 알린다.
            result = replace(result, answer=f"[{', '.join(missed)}]\n{result.answer}")
        results.append(result)
    # 처음 조회한 기록은 첫 결과에 한 번만 남긴다.
    calls, steps = first.calls + results[0].calls, first.steps + results[0].steps
    return [replace(results[0], calls=calls, steps=steps), *results[1:]]


async def run_turn(
    graph: AgentGraph,
    scope: RunContext,
    text: str,
    intents: Collection[Intent],
    *,
    has_draft: bool,
    splitter: ExecutionHarness,
) -> AsyncIterator[RunResult]:
    """섞인 말을 경로별로 나눠 처리하고 끝나는 대로 돌려준다. 한 경로가 실패해도 나머지는 이어 간다."""
    parts: dict[tuple[tuple[str, ...], AgentId | None], list[Intent]] = {}
    for intent, route in ROUTES.items():
        if intent in intents:
            parts.setdefault(route, []).append(intent)

    async def handle(handoff: AgentId | None, part: list[Intent]) -> list[RunResult]:
        # 새 요청이 함께 있으면 고칠 대상이 그 요청이므로 초안이 없어도 접수로 넘긴다.
        if part == ["DRAFT_UPDATE"] and not has_draft:
            answer = (
                "작성 중인 초안이 없습니다. 새로 요청하시려면 품목과 수량을 알려 주세요. "
                "이미 등록한 요청은 고칠 수 없고 ERP에서 삭제해야 합니다."
            )
            return [RunResult(scope, "DONE", (), (), answer=answer, reason="DRAFT_NOT_FOUND")]
        checked = ()
        if handoff == "intake" and "OUT_OF_SCOPE" in intents:
            scoped = await check_scope(
                splitter,
                scope,
                text,
                new_request="NEW_REQUEST" in part,
                changes_draft="DRAFT_UPDATE" in part and has_draft,
            )
            if scoped.reason:
                return [scoped]
            checked = scoped.calls
        share = ", ".join(SHARES[intent] for intent in part)
        focus = f"다음 부분만 처리하고 나머지는 언급하지 않는다: {share}"
        # 도구를 여는 경로가 STATUS뿐이라 호출 한도를 경로끼리 합쳐 세지 않는다.
        answers = await run_intent(
            graph, scope, text, part[0], focus=focus if len(parts) > 1 else ""
        )
        if handoff == "intake" and answers[0].answer:
            answers = [replace(answers[0], answer=f"{answers[0].answer}\n\n{NOT_SAVED}")]
        return [replace(answers[0], calls=checked + answers[0].calls), *answers[1:]]

    for (_, handoff), part in parts.items():
        try:
            answers = await handle(handoff, part)
        except Exception:
            # 예외 내용은 로그 형식이 가린다. 앞에서 보낸 답은 남고 뒤의 경로도 이어 간다.
            logger.exception(
                "requester route failed: %s",
                ", ".join(part),
                extra={"pr_id": scope.purchase_request_id, "agent_id": scope.agent_id},
            )
            answers = [RunResult(scope, "FAILED", (), (), reason="ROUTE_ERROR")]
        for answer in answers:
            yield answer
