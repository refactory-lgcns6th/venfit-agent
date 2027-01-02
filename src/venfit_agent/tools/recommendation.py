"""Recommend vendors for one line: criteria (T-28), candidates, judgments, ranking, then T-13."""

from uuid import UUID

from ..clients.backend import ToolClient
from ..harness import RunContext
from .candidates import ACTIVE, Compared, LeftOut, Steps, Trading, select_candidates
from .item_search import Candidate, SearchFailed
from .ranking import rank_vendors, reason_for
from .rfq_mail import Input
from .spec_match import SpecResult
from .vendor_judge import Criterion, judge_vendors


class RecommendationFailed(Exception):
    """The evaluation did not finish. The message is the reason and never holds business data."""


class Evaluation(Input):
    """The part of a T-28 run the recommendation needs."""

    eval_run_id: UUID
    criteria: list[Criterion]


class Saved(Input):
    runs: list[Evaluation]


async def read_criteria(tools: ToolClient, scope: RunContext, eval_run_id: UUID) -> list[Criterion]:
    path = f"/purchase-request-lines/{scope.purchase_request_line_id}/recommendation"
    found = await tools.request(scope, "GET", path, params={"evalRunId": str(eval_run_id)})
    saved = Saved.model_validate(found["data"])
    if [run.eval_run_id for run in saved.runs] != [eval_run_id]:
        raise RecommendationFailed("EVALUATION_MISMATCH")
    return saved.runs[0].criteria


def _judgments(criteria: list[Criterion], found: Compared, others: list[SpecResult]) -> list[dict]:
    """others holds one judgment per criterion that is not a spec, in order."""
    specs, rest = iter(found.match.results), iter(others)
    judgments = []
    for criterion in criteria:
        is_spec = criterion.meta_code == "product_spec"
        result = next(specs if is_spec else rest)
        judgments.append(
            {
                "criterionKey": criterion.criterion_key,
                "round": "CODE" if result.judged_by == "CODE" else "FIRST",
                "isRequired": criterion.is_required,
                "verdict": result.verdict,
                "judgedBy": result.judged_by,
                "reason": result.reason,
                "unknownReason": result.unknown_reason,
                "appliesTo": {"productModelRef": found.evidence.model_ref} if is_spec else None,
                "evidenceIds": [str(number) for number in result.evidence_ids],
            }
        )
    return judgments


def _body(vendor: Candidate, trading: Trading, reason: str, spec_match: str, total: int) -> dict:
    """An evaluation that leaves the vendor out. The backend finds the exclusion reason itself."""
    return {
        "status": "EXCLUDED",
        "erpTradingStatus": trading,
        "businessRegNo": vendor.business_reg_no,
        "bizStatus": vendor.biz_status,
        "rank": None,
        "reason": reason,
        "reasonEvidenceIds": [],
        "specMatch": spec_match,
        "itemMatch": {"matchedSpecCount": 0, "totalSpecCount": total, "matches": []},
        "judgments": [],
    }


def left_out(found: LeftOut, total: int) -> dict:
    trading = found.trading
    if not found.has_item:
        reason, spec_match = "요청과 같은 품목의 상품을 찾지 못함", "NOT_MATCHED"
    elif trading is None:
        reason, spec_match = f"영업 상태가 {ACTIVE}로 확인되지 않음", "PENDING"
    elif trading == "RESTRICTED":
        reason, spec_match = "ERP에서 거래가 제한된 업체임", "PENDING"
    else:
        reason, spec_match = "ERP 거래 상태를 확인하지 못함", "PENDING"
    # T-13 needs a status even when the ERP was not asked. This one can never pass the vendor.
    return _body(found.vendor, trading or "LOOKUP_FAILED", reason, spec_match, total)


def evaluated(found: Compared, criteria: list[Criterion], others: list[SpecResult]) -> dict:
    """RECOMMENDABLE when every required criterion is met. The rank is set later."""
    judgments = _judgments(criteria, found, others)
    total = len(found.match.results)
    if found.match.outcome == "보류":
        spec_match = "PENDING"
    else:
        spec_match = "VERIFIED" if found.met == total else "PARTIAL"
    body = _body(found.vendor, found.trading, reason_for(found), spec_match, total)
    spec_ids = [number for judged in judgments for number in judged["evidenceIds"]]
    # Without specs to compare, the evidence is that the vendor supplies this listing.
    reason_ids = list(dict.fromkeys(spec_ids)) or list(found.evidence.supply_ids)
    if all(judged["verdict"] == "MET" for judged in judgments if judged["isRequired"]):
        body["status"] = "RECOMMENDABLE" if reason_ids else "NOT_RECOMMENDED"
    return body | {
        "reasonEvidenceIds": reason_ids,
        "itemMatch": {
            "matchedSpecCount": found.met,
            "totalSpecCount": total,
            # shortcut: the format of a match is not agreed yet, so this is the item as T-07 gave it.
            "matches": [{"itemId": found.listing.item_id, "rawName": found.listing.raw_name}],
        },
        "judgments": judgments,
    }


async def save(
    tools: ToolClient, scope: RunContext, eval_run_id: UUID, bodies: dict[int, dict]
) -> None:
    # T-13 refuses a sixth vendor in the top five, and an interrupted run leaves its ranks behind.
    # Saving the vendors without a rank first and rank 1 last moves the old ones out in time.
    for v in sorted(bodies, key=lambda v: bodies[v]["rank"] or len(bodies) + 1, reverse=True):
        path = f"/eval-runs/{eval_run_id}/vendors/{v}"
        await tools.request(scope, "PUT", path, payload=bodies[v])


async def recommend(
    steps: Steps,
    tools: ToolClient,
    scope: RunContext,
    eval_run_id: UUID,
    item_name: str,
    embedding_model: str,
) -> None:
    """Everything is looked up and judged before the first save, so a failure saves no vendor."""
    criteria = await read_criteria(tools, scope, eval_run_id)
    specs = [c.value for c in criteria if c.meta_code == "product_spec"]
    try:
        found = await select_candidates(steps, tools, scope, item_name, specs, embedding_model)
    except SearchFailed as exc:
        raise RecommendationFailed(str(exc)) from None
    compared = {v: vendor for v, vendor in found.items() if isinstance(vendor, Compared)}
    others = judge_vendors([c for c in criteria if c.meta_code != "product_spec"], compared)
    bodies = {
        v: evaluated(compared[v], criteria, others[v])
        if v in compared
        else left_out(vendor, len(specs))
        for v, vendor in found.items()
    }
    fit = {v: compared[v] for v, body in bodies.items() if body["status"] == "RECOMMENDABLE"}
    for rank, v in enumerate(rank_vendors(fit), 1):
        bodies[v]["rank"] = rank
    await save(tools, scope, eval_run_id, bodies)
