"""Recommend vendors for one line: criteria (T-28), listings (T-07), ERP (T-08), specs, then T-13."""

import asyncio
import os
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from datetime import timedelta, timezone
from typing import Literal, Self
from uuid import UUID

from langchain_core.language_models import BaseChatModel

from ..clients.backend import SlowAnswer, ToolClient
from ..harness import RunContext
from .item_search import Candidate, Embed, ItemSearch, SearchFailed, find_items, run_all
from .rfq_mail import Input, Spec, flat
from .spec_link import SpecLinker
from .spec_match import SpecResult, ValueJudge, VendorMatch, match_vendors

ACTIVE = "계속사업자"
LOOKUPS = 4  # T-08 or T-09 calls at once.
KST = timezone(timedelta(hours=9))

Trading = Literal["TRADABLE", "RESTRICTED", "UNREGISTERED", "LOOKUP_FAILED"]


class RecommendationFailed(Exception):
    """The evaluation did not finish. The message is the reason and never holds business data."""


class Criterion(Input):
    criterion_key: str
    is_required: bool
    meta_code: str | None = None
    value: object = None


class Evaluation(Input):
    """The part of a T-28 run the recommendation needs."""

    eval_run_id: UUID
    criteria: list[Criterion]


class Saved(Input):
    runs: list[Evaluation]


class History(Input):
    """The part of T-08 that decides whether the vendor can be recommended."""

    trading_status: Trading


class EvidenceRef(Input):
    id: str


class Fact(Input):
    meta_code: str
    status: str
    collection_origin: str
    product_model_ref: str | None
    site_ref: str | None
    evidence_refs: list[EvidenceRef]


class Facts(Input):
    values: list[Fact]


@dataclass(frozen=True)
class Evidence:
    """What T-13 accepts as evidence for one listing of a vendor."""

    model_ref: str
    spec_ids: frozenset[str]
    supply_ids: tuple[str, ...]


@dataclass(frozen=True)
class Steps:
    """The model steps of a recommendation."""

    search: ItemSearch
    linker: SpecLinker
    judge: ValueJudge

    @classmethod
    def build(cls, model: BaseChatModel, embed: Embed) -> Self:
        return cls(ItemSearch(model, embed), SpecLinker(model, embed), ValueJudge(model))


async def read_criteria(tools: ToolClient, scope: RunContext, eval_run_id: UUID) -> list[Criterion]:
    path = f"/purchase-request-lines/{scope.purchase_request_line_id}/recommendation"
    found = await tools.request(scope, "GET", path, params={"evalRunId": str(eval_run_id)})
    saved = Saved.model_validate(found["data"])
    if [run.eval_run_id for run in saved.runs] != [eval_run_id]:
        raise RecommendationFailed("EVALUATION_MISMATCH")
    return saved.runs[0].criteria


async def read_trading(tools: ToolClient, scope: RunContext, registration_no: str) -> Trading:
    """Asked once more when the ERP does not answer. Other vendors go on without this one."""
    for _ in range(2):
        try:
            found = await tools.request(
                scope, "GET", f"/erp/suppliers/{registration_no}/transactions"
            )
        except SlowAnswer:
            continue
        status = History.model_validate(found["data"]).trading_status
        if status != "LOOKUP_FAILED":
            return status
    return "LOOKUP_FAILED"


async def read_evidence(
    tools: ToolClient, scope: RunContext, vendor_id: int, listing: int
) -> Evidence:
    """A listing linked to a common product goes by the product, and only T-09 knows which one."""
    own_ref = f"listing_item:{listing}"
    found = await tools.request(
        scope,
        "GET",
        f"/vendors/{vendor_id}/meta",
        params={"metaCodes": ["product_spec", "supply_kind"], "productModelRef": own_ref},
    )
    facts = [
        fact
        for fact in Facts.model_validate(found["data"]).values
        if fact.product_model_ref
        and fact.status == "CONFIRMED"
        and fact.collection_origin == "BASE"
    ]

    def ids(code: str, facts: Iterable[Fact]) -> list[str]:
        return [ref.id for fact in facts if fact.meta_code == code for ref in fact.evidence_refs]

    return Evidence(
        facts[0].product_model_ref if facts else own_ref,
        # A judgment of a spec names no site.
        frozenset(ids("product_spec", (fact for fact in facts if not fact.site_ref))),
        tuple(ids("supply_kind", facts)),
    )


def _checked(result: SpecResult, evidence: Evidence) -> SpecResult:
    """T-13 refuses evidence the mirror does not have, so such a judgment is not one."""
    if evidence.spec_ids.issuperset(map(str, result.evidence_ids)):
        return result
    return SpecResult(
        "UNKNOWN", "규격의 근거를 업체 자료에서 확인하지 못함", unknown_reason="NO_RESULT"
    )


def _judgments(
    criteria: list[Criterion], results: list[SpecResult], evidence: Evidence
) -> list[dict]:
    """results holds one judgment per spec criterion, in order."""
    # shortcut: the criteria other than specs are not evaluated yet, and are saved as not tried.
    not_tried = SpecResult("UNKNOWN", "아직 확인하지 않음", unknown_reason="NOT_TRIED")
    given = iter(results)
    judgments = []
    for criterion in criteria:
        is_spec = criterion.meta_code == "product_spec"
        result = next(given) if is_spec else not_tried
        judgments.append(
            {
                "criterionKey": criterion.criterion_key,
                "round": "CODE" if result.judged_by == "CODE" else "FIRST",
                "isRequired": criterion.is_required,
                "verdict": result.verdict,
                "judgedBy": result.judged_by,
                "reason": result.reason,
                "unknownReason": result.unknown_reason,
                "appliesTo": {"productModelRef": evidence.model_ref} if is_spec else None,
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


def left_out(vendor: Candidate, trading: Trading | None, chosen: bool, total: int) -> dict:
    """A vendor whose specs are not compared."""
    if not chosen:
        reason, spec_match = "요청과 같은 품목의 상품을 찾지 못함", "NOT_MATCHED"
    elif trading is None:
        reason, spec_match = f"영업 상태가 {ACTIVE}로 확인되지 않음", "PENDING"
    elif trading == "RESTRICTED":
        reason, spec_match = "ERP에서 거래가 제한된 업체임", "PENDING"
    else:
        reason, spec_match = "ERP 거래 상태를 확인하지 못함", "PENDING"
    # T-13 needs a status even when the ERP was not asked. This one can never pass the vendor.
    return _body(vendor, trading or "LOOKUP_FAILED", reason, spec_match, total)


def evaluated(
    vendor: Candidate,
    trading: Trading,
    match: VendorMatch,
    criteria: list[Criterion],
    evidence: Evidence,
) -> dict:
    """RECOMMENDABLE when every required criterion is met. The rank is set later."""
    judgments = _judgments(criteria, match.results, evidence)
    total, met = len(match.results), sum(r.verdict == "MET" for r in match.results)
    if match.outcome == "보류":
        spec_match = "PENDING"
    else:
        spec_match = "VERIFIED" if met == total else "PARTIAL"
    listing = next(i for i in vendor.matched_items if i.item_id == match.listing_item_id)
    counted = f"요청 규격 {total}개 중 {met}개가 맞음" if total else "확인할 규격 없음"
    as_of = vendor.biz_status_as_of
    checked = f"({as_of.astimezone(KST):%Y-%m-%d} 기준)" if as_of else ""
    erp = "ERP 거래 가능" if trading == "TRADABLE" else "ERP 미등록"
    reason = f"{flat(listing.raw_name)}: {counted}. {ACTIVE}{checked}, {erp}"
    body = _body(vendor, trading, reason, spec_match, total)
    spec_ids = [number for judged in judgments for number in judged["evidenceIds"]]
    # Without specs to compare, the evidence is that the vendor supplies this listing.
    reason_ids = list(dict.fromkeys(spec_ids)) or list(evidence.supply_ids)
    if all(judged["verdict"] == "MET" for judged in judgments if judged["isRequired"]):
        body["status"] = "RECOMMENDABLE" if reason_ids else "NOT_RECOMMENDED"
    return body | {
        "reasonEvidenceIds": reason_ids,
        "itemMatch": {
            "matchedSpecCount": met,
            "totalSpecCount": total,
            # shortcut: the format of a match is not agreed yet, so this is the item as T-07 gave it.
            "matches": [{"itemId": listing.item_id, "rawName": listing.raw_name}],
        },
        "judgments": judgments,
    }


async def each[K, T](call: Callable[[K], Awaitable[T]], keys: Iterable[K]) -> dict[K, T]:
    slots = asyncio.Semaphore(LOOKUPS)

    async def one(key: K) -> tuple[K, T]:
        async with slots:
            return key, await call(key)

    return dict(await run_all(map(one, keys)))


async def recommend(
    steps: Steps | None,
    tools: ToolClient,
    scope: RunContext,
    eval_run_id: UUID,
    item_name: str,
) -> None:
    """steps is None until the service has an embedding model to call.

    Everything is looked up and judged before the first save, so a failure saves no vendor.
    """
    embedding_model = os.getenv("TERM_EMBEDDING_MODEL_ID")
    if not embedding_model or not steps:
        raise RecommendationFailed("EMBEDDING_MODEL_MISSING")
    criteria = await read_criteria(tools, scope, eval_run_id)
    specs = [c.value for c in criteria if c.meta_code == "product_spec"]
    asked = [Spec.model_validate(spec) for spec in specs]
    try:
        found, chosen = await find_items(
            steps.search, tools, scope, item_name, specs, embedding_model
        )
        vendors = {vendor.vendor_id: vendor for vendor in found if vendor.matched_items}
        active = [v for v in chosen if (vendors[v].biz_status or "").strip() == ACTIVE]
        trading = await each(
            lambda v: read_trading(tools, scope, vendors[v].business_reg_no), active
        )
        can_trade = [v for v in active if trading[v] in ("TRADABLE", "UNREGISTERED")]
        matches = (
            await match_vendors(
                steps.linker,
                steps.judge,
                tools,
                scope,
                item_name,
                asked,
                {v: chosen[v] for v in can_trade},
            )
            if can_trade
            else {}
        )
    except SearchFailed as exc:
        raise RecommendationFailed(str(exc)) from None
    evidence = await each(
        lambda v: read_evidence(tools, scope, v, matches[v].listing_item_id), matches
    )
    matches = {
        v: replace(match, results=[_checked(r, evidence[v]) for r in match.results])
        for v, match in matches.items()
    }
    bodies = {
        v: evaluated(vendor, trading[v], matches[v], criteria, evidence[v])
        if v in matches
        else left_out(vendor, trading.get(v), v in chosen, len(specs))
        for v, vendor in vendors.items()
    }

    # shortcut: the ranking is provisional until the team settles it. Vendors whose spec names are
    # certain come first, then the order of T-07. Past trades do not count (SUP-02).
    def unsure(vendor_id: int) -> int:
        return sum(r.verdict == "MET" and not r.sure for r in matches[vendor_id].results)

    fit = [v for v, body in bodies.items() if body["status"] == "RECOMMENDABLE"]
    for rank, v in enumerate(sorted(fit, key=unsure), 1):
        bodies[v]["rank"] = rank
    # T-13 refuses a sixth vendor in the top five, and an interrupted run leaves its ranks behind.
    # Saving the vendors without a rank first and rank 1 last moves the old ones out in time.
    for v in sorted(bodies, key=lambda v: bodies[v]["rank"] or len(bodies) + 1, reverse=True):
        path = f"/eval-runs/{eval_run_id}/vendors/{v}"
        await tools.request(scope, "PUT", path, payload=bodies[v])
