"""요청자 경로. 의도는 모델이 고르고, 어디로 보낼지는 이 표가 정한다."""

import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Collection
from dataclasses import replace
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field, ValidationError, model_validator

from .consent import check_scope
from .harness import ExecutionHarness, RunContext, RunResult
from .harness.state import ToolArtifact
from .intent import Intent
from .orchestration import AgentGraph
from .roles import AGENTS, AgentId
from .tools.rfq_mail import KST

logger = logging.getLogger(__name__)

CHOICE_EVENT = "target.choice"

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
    "이번에 답할 구매요청은 {}이다. 하나씩 따로 조회한다. "
    "다른 구매요청과 지난 대화는 조회하거나 언급하지 않는다."
)

NOT_LOOKED_UP = (
    "어느 구매요청인지 정하지 못해 조회하지 않았습니다. "
    "본인의 구매요청만 조회할 수 있으니 PR 번호나 품목명을 알려 주세요."
)

# 연결된 건은 작성 중일 수도, 등록 결과를 기다릴 수도, 등록을 마친 뒤 새로 생긴 초안일 수도 있다.
# 그래서 이 대화의 구매요청이 어떤 상태인지는 말하지 않는다.
NO_PR_NUMBER = (
    "어느 구매요청을 물으셨는지 확인하지 못했습니다. "
    "PR 번호나 품목명을 알려 주시면 진행 단계를 확인하겠습니다."
)

# 연결된 PR 번호가 없는 지난 대화
UNLINKED = {
    "LINKED": "PR 번호 없음",
    "BEFORE_REGISTRATION": "구매요청 등록 전",
    "ITEM_UNIDENTIFIED": "품목 미식별",
    "UNVERIFIED": "연결된 구매요청을 확인하지 못함",
}

# shortcut: 접수 모델이 저장한 것처럼 답할 수 있어 코드가 붙인다. 작성 중인 초안도 고쳐 저장하면 지운다.
NOT_SAVED = (
    "이번에 말씀하신 내용은 초안에 저장하지 않았습니다. "
    "작성 중인 초안을 채팅으로 고치는 기능은 준비 중입니다. "
    "이미 담긴 품목은 초안에서 확인해 주세요."
)


class _Target(BaseModel):
    purchaseRequestId: str = Field(min_length=1)
    erpPrNo: str | None


class _Candidate(_Target):
    itemNames: list[str]


class _Line(BaseModel):
    itemName: str | None = None


class _Status(_Target):
    # 등록 전 초안은 PR 번호와 단계가 비어 있다.
    stage: str | None
    lines: list[_Line]
    asOf: str = Field(min_length=1)


class _StatusLookup(BaseModel):
    """T-05 응답에서 되묻기와 답변에 필요한 필드. 둘 중 하나만 오고, 못 찾으면 빈 후보 목록이 온다."""

    candidates: list[_Candidate] | None = None
    status: _Status | None = None

    @model_validator(mode="after")
    def _only_one(self):
        if (self.candidates is None) == (self.status is None):
            raise ValueError("candidates and status are exclusive")
        return self


class _Session(BaseModel):
    lastActiveAt: AwareDatetime
    linkStatus: Literal["LINKED", "BEFORE_REGISTRATION", "ITEM_UNIDENTIFIED", "UNVERIFIED"]
    prNos: list[str]
    items: list[_Line]


class _SessionLookup(BaseModel):
    sessions: list[_Session]
    more: bool


def _require_lookup(result: RunResult, tools: tuple[str, ...]) -> RunResult:
    """조회에 성공하고 응답 형식도 맞는 답변만 통과시킨다. 조회 내용과 답변이 맞는지는 보지 않는다."""
    if result.status != "DONE":
        return result
    reason = None
    if not any(call.name in tools and call.status == "OK" for call in result.calls):
        reason = "LOOKUP_REQUIRED"
    received = [artifact.data for artifact in _lookups(result)]
    looked_up = sum(call.name == "T-05" for call in result.calls)
    tool = "T-05"
    try:
        # 빈 응답(null)은 근거로 남지 않으므로 조회 횟수와 비교해 찾는다. 실패한 조회는 여기까지 오지 않는다.
        for data in received + [None] * (looked_up - len(received)):
            _StatusLookup.model_validate(data)
        tool = "T-23"
        for artifact in _lookups(result, tool):
            _SessionLookup.model_validate(artifact.data)
    except ValidationError:
        # 예외 메시지에 조회 내용이 들어 있어 남기지 않는다.
        scope = result.scope
        extra = {"pr_id": scope.purchase_request_id, "agent_id": scope.agent_id}
        logger.warning("%s response has an unexpected format", tool, extra=extra)
        reason = "LOOKUP_INVALID"
    if not reason:
        return result
    return replace(result, status="STOPPED", answer=None, reason=reason)


def _lookups(result: RunResult, tool: str = "T-05") -> list[ToolArtifact]:
    return [artifact for artifact in result.artifacts if artifact.tool_id == tool]


def _status_ids(result: RunResult) -> set[str]:
    found = (artifact.data.get("status") for artifact in _lookups(result))
    return {status["purchaseRequestId"] for status in found if status}


def _all_without_pr_no(result: RunResult) -> bool:
    """조회한 것이 모두 PR 번호가 없는지. 이때의 빈 단계는 추천을 기다리는 단계와 구분되지 않는다."""
    found = [status for artifact in _lookups(result) if (status := artifact.data.get("status"))]
    return bool(found) and not any(status["erpPrNo"] for status in found)


def _merge(lists: list[list[dict]]) -> list[dict]:
    return list({row["purchaseRequestId"]: row for rows in lists for row in rows}.values())


def _ask_target(result: RunResult, candidates: list[dict]) -> RunResult:
    """모델의 답변을 버리고 코드가 되묻는다. 후보는 T-05에서 받은 행 그대로 화면용 이벤트에 담는다."""
    if candidates:
        reason = "TARGET_CHOICE"
        question = "해당하는 구매요청이 아래와 같습니다. 어느 건인지 PR 번호로 알려 주세요."
        names = (
            f"{row['erpPrNo'] or 'PR 번호 없음'} ({', '.join(row['itemNames'])})"
            for row in candidates
        )
        answer = "\n- ".join([question, *names])
        artifacts = (ToolArtifact(CHOICE_EVENT, {"candidates": candidates}),)
    else:
        reason = "TARGET_NOT_FOUND"
        # 모델이 조건을 바꿔 다시 조회했을 수 있으므로 요청이 없다고 단정하지 않는다.
        answer = (
            "말씀하신 내용으로는 본인의 구매요청을 찾지 못했습니다. "
            "PR 번호나 품목명을 다시 알려 주세요."
        )
        artifacts = ()
    return replace(result, answer=answer, reason=reason, artifacts=artifacts)


def _list_sessions(result: RunResult, lookups: list[ToolArtifact]) -> RunResult:
    """지난 대화는 코드가 쓴다. 대화에는 진행 단계가 없는데 모델이 지어내거나 하나만 골라 말할 수 있다."""
    blocks, found = [], False
    for artifact in lookups:
        args, data = artifact.args, _SessionLookup.model_validate(artifact.data)
        terms = [args.get(key) for key in ("pr_no", "item_name", "item_code")]
        if args.get("from_date") or args.get("to_date"):
            terms.append(f"{args.get('from_date') or ''}~{args.get('to_date') or ''}")
        condition = f" ({', '.join(filter(None, terms))})" if any(terms) else ""
        if not data.sessions:
            blocks.append(f"조건에 맞는 지난 대화를 찾지 못했습니다.{condition}")
            continue
        found = True
        rows = [f"지난 대화 검색 결과입니다.{condition}"]
        for row in data.sessions:
            names = ", ".join(dict.fromkeys(item.itemName for item in row.items if item.itemName))
            target = ", ".join(row.prNos) or UNLINKED[row.linkStatus]
            day = f"{row.lastActiveAt.astimezone(KST):%Y-%m-%d}"
            rows.append(f"- {day} · {target}" + (f" ({names})" if names else ""))
        if data.more:
            rows.append(
                f"{len(data.sessions)}건만 보여 드립니다. 품목명이나 기간으로 좁힐 수 있습니다."
            )
        blocks.append("\n".join(rows))
    blocks.append(
        "진행 단계는 PR 번호를 알려 주시면 확인하겠습니다."
        if found
        else "PR 번호, 품목명이나 기간을 다시 알려 주세요."
    )
    reason = "SESSION_LIST" if found else "SESSION_NOT_FOUND"
    answer = "\n".join(dict.fromkeys(blocks))
    return replace(result, answer=answer, reason=reason, artifacts=tuple(lookups))


def _said(text: str, number: str | None) -> bool:
    """요청자가 PR 번호나 품목명을 그대로 말했는지. 다른 번호의 일부는 세지 않는다."""
    whole = rf"(?<![0-9A-Za-z]){re.escape(number or '')}(?![0-9A-Za-z])"
    return bool(number and re.search(whole, text, re.IGNORECASE))


def _split_targets(result: RunResult, text: str) -> tuple[dict[str, dict], list[dict], list[str]]:
    """답할 구매요청, 되물을 후보, 찾지 못한 검색 조건을 나눈다."""
    clear, unclear, missed, named = {}, [], [], set()
    for artifact in _lookups(result):
        # 백엔드처럼 공백은 조건이 없는 것으로 본다.
        number, name = ((artifact.args.get(k) or "").strip() for k in ("erp_pr_no", "item_name"))
        term = number or name
        rows = artifact.data.get("candidates") or []
        if status := artifact.data.get("status"):
            if not term:
                continue  # 조건 없이 조회한 지금의 구매요청은 요청자가 말한 건인지 알 수 없다.
            names = [line["itemName"] for line in status["lines"] if line.get("itemName")]
            rows = [{key: status[key] for key in _Target.model_fields} | {"itemNames": names}]
        if not rows:
            missed.append(term or "지금 구매요청")
        elif len(rows) > 1:
            unclear.append(rows)
        else:
            clear[rows[0]["purchaseRequestId"]] = rows[0]
            if _said(text, term) or _said(text, rows[0]["erpPrNo"]):
                named.add(rows[0]["purchaseRequestId"])
    # 지난 대화를 찾아본 뒤 모델이 골라 조회한 것은 요청자가 말한 건인지 알 수 없다.
    if past := _lookups(result, "T-23"):
        seen = {no for artifact in past for row in artifact.data["sessions"] for no in row["prNos"]}
        # 지난 대화 목록에 나오지 않는 건은 후보로 보여 준다.
        unclear += [
            [row] for key, row in clear.items() if key not in named and row["erpPrNo"] not in seen
        ]
        clear = {key: row for key, row in clear.items() if key in named}
    # 여러 후보를 봤거나 찾지 못한 뒤에는 모델이 고르거나 조건을 바꾼 것일 수 있다.
    # 그래서 요청자가 PR 번호를 직접 말한 건만 답하고 나머지는 되묻는다.
    doubtful = _merge([list(clear.values()) if missed else [], *unclear])
    for row in doubtful:
        if not _said(text, row["erpPrNo"]):
            clear.pop(row["purchaseRequestId"], None)
    unclear = [row for row in doubtful if row["purchaseRequestId"] not in clear]
    # 조건을 바꿔 다시 찾아 답한 번호는 못 찾았다고 하지 않는다.
    answered = {(row["erpPrNo"] or "").casefold() for row in clear.values()}
    missed = [term for term in dict.fromkeys(missed) if term.casefold() not in answered]
    return clear, unclear, missed


async def run_intent(
    graph: AgentGraph, scope: RunContext, text: str, intent: Intent, *, focus: str = ""
) -> list[RunResult]:
    """의도에 맞는 경로로 실행한다. 상태 질문은 정해진 구매요청만 답하고, 정해지지 않은 건은 되묻는다."""
    tools, handoff = ROUTES[intent]
    if tools and not graph.harness.policy.candidates(scope, tools):
        return [RunResult(scope, "STOPPED", (), (), reason="LOOKUP_UNAVAILABLE")]
    if tools:
        today = datetime.now(KST)
        # "지난주" 같은 말을 날짜로 바꿀 수 있게 알린다.
        date = f"오늘은 {today:%Y-%m-%d} {'월화수목금토일'[today.weekday()]}요일이다."
        focus = "\n".join(filter(None, (date, focus)))
    first = await graph.run(scope, text, allowed_tools=tools, handoff=handoff, focus=focus)
    if not tools:
        return [first]
    first = _require_lookup(first, tools)
    if first.reason == "LOOKUP_REQUIRED":
        # 남의 요청을 묻는 말처럼 모델이 조회하지 않기로 한 때다. 고장이 아니므로 다시 시도하라고 하지 않는다.
        return [replace(first, status="DONE", answer=NOT_LOOKED_UP)]
    if first.status != "DONE":
        return [first]
    clear, unclear, missed = _split_targets(first, text)
    sessions = _lookups(first, "T-23")
    if not (clear or unclear or missed or sessions) and _all_without_pr_no(first):
        return [replace(first, answer=NO_PR_NUMBER, reason="NO_PR_NUMBER", artifacts=())]
    label = ", ".join(row["erpPrNo"] or "PR 번호 없음" for row in clear.values())
    answered = not clear or _status_ids(first) == clear.keys()
    if answered and not (unclear or missed or sessions):
        return [replace(first, answer=f"[{label}]\n{first.answer}") if clear else first]
    results = []
    if clear:
        # 첫 답변에는 되물을 건이나 지난 대화도 섞여 있어, 정해진 건만 다시 조회해 답한다.
        result = await graph.run(
            scope,
            text,
            allowed_tools=("T-05",),
            previous_calls=first.calls,
            focus="\n".join(filter(None, (focus, TARGET_FOCUS.format(label)))),
        )
        result = _require_lookup(result, ("T-05",))
        if result.status == "DONE":
            again = [artifact.data.get("candidates") or [] for artifact in _lookups(result)]
            if _status_ids(result) == clear.keys() and not any(again):
                result = replace(result, answer=f"[{label}]\n{result.answer}")
            else:
                # 다른 건을 조회했거나 못 찾았어도 처음 찾은 건은 함께 보여 준다.
                result = _ask_target(result, _merge([list(clear.values()), *again]))
        if result.reason in {"PERMISSION_DENIED", "POLICY_UNAVAILABLE"}:
            # 권한을 확인하지 못하면 앞서 조회한 내용도 답하지 않는다.
            unclear, missed, sessions = [], [], []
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
    if sessions:
        results.append(_list_sessions(rest, sessions))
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
    save_new: Callable[[str], Awaitable[RunResult]] | None = None,
) -> AsyncIterator[RunResult]:
    """섞인 말을 경로별로 나눠 처리하고 끝나는 대로 돌려준다. 한 경로가 실패해도 나머지는 이어 간다.

    save_new는 품목이 없는 초안에 새 요청을 저장한다. 작성 중인 초안이 있으면 쓰지 않는다.
    """

    def failed(part: Collection[Intent]) -> RunResult:
        # 예외 내용은 로그 형식이 가린다. 앞에서 보낸 답은 남고 뒤의 경로도 이어 간다.
        logger.exception(
            "requester route failed: %s",
            ", ".join(part),
            extra={"pr_id": scope.purchase_request_id, "agent_id": scope.agent_id},
        )
        return RunResult(scope, "FAILED", (), (), reason="ROUTE_ERROR")

    scoped = None
    changes_draft = "DRAFT_UPDATE" in intents and has_draft
    if "OUT_OF_SCOPE" in intents and ("NEW_REQUEST" in intents or changes_draft):
        try:
            scoped = await check_scope(
                splitter,
                scope,
                text,
                new_request="NEW_REQUEST" in intents,
                changes_draft=changes_draft,
            )
        except Exception:
            scoped = failed(["OUT_OF_SCOPE"])
        if scoped.status == "DONE" and scoped.reason:
            # 접수하지 않는 일은 되묻는 글에서 알린다. 모델이 따로 답하면 받을 품목까지 거절할 수 있다.
            intents = [intent for intent in intents if intent != "OUT_OF_SCOPE"]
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
        if handoff == "intake" and scoped:
            if scoped.reason:
                return [scoped]
            checked = scoped.calls
        if handoff == "intake" and save_new and not has_draft:
            saved = await save_new(text)
            return [replace(saved, calls=checked + saved.calls)]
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
            answers = [failed(part)]
        for answer in answers:
            yield answer
