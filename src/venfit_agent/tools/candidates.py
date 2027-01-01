"""Select the vendors for one line: listings (T-07), ERP (T-08), specs, then evidence (T-09)."""

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from typing import Literal, Self

from langchain_core.language_models import BaseChatModel

from ..clients.backend import SlowAnswer, ToolClient
from ..harness import RunContext
from .item_search import Candidate, Embed, Item, ItemSearch, find_items, run_all
from .rfq_mail import Input, Spec
from .spec_link import SpecLinker
from .spec_match import SpecResult, ValueJudge, VendorMatch, match_vendors

ACTIVE = "계속사업자"
LOOKUPS = 4  # T-08 or T-09 calls at once.

Trading = Literal["TRADABLE", "RESTRICTED", "UNREGISTERED", "LOOKUP_FAILED"]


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


@dataclass(frozen=True)
class LeftOut:
    """A vendor whose specs are not compared. trading is None when the ERP was not asked."""

    vendor: Candidate
    has_item: bool
    trading: Trading | None


@dataclass(frozen=True)
class Compared:
    """A vendor that can be traded with, judged on every requested spec by its best listing."""

    vendor: Candidate
    trading: Trading
    match: VendorMatch
    evidence: Evidence

    @property
    def listing(self) -> Item:
        items = self.vendor.matched_items
        return next(item for item in items if item.item_id == self.match.listing_item_id)

    @property
    def met(self) -> int:
        return sum(result.verdict == "MET" for result in self.match.results)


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


async def each[K, T](call: Callable[[K], Awaitable[T]], keys: Iterable[K]) -> dict[K, T]:
    slots = asyncio.Semaphore(LOOKUPS)

    async def one(key: K) -> tuple[K, T]:
        async with slots:
            return key, await call(key)

    return dict(await run_all(map(one, keys)))


async def select_candidates(
    steps: Steps,
    tools: ToolClient,
    scope: RunContext,
    item_name: str,
    specs: list,
    embedding_model: str,
) -> dict[int, LeftOut | Compared]:
    """Every vendor T-07 found with a listing, in its order."""
    asked = [Spec.model_validate(spec) for spec in specs]
    found, chosen = await find_items(steps.search, tools, scope, item_name, specs, embedding_model)
    vendors = {vendor.vendor_id: vendor for vendor in found if vendor.matched_items}
    active = [v for v in chosen if (vendors[v].biz_status or "").strip() == ACTIVE]
    trading = await each(lambda v: read_trading(tools, scope, vendors[v].business_reg_no), active)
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
    evidence = await each(
        lambda v: read_evidence(tools, scope, v, matches[v].listing_item_id), matches
    )

    def result(v: int) -> LeftOut | Compared:
        if v not in matches:
            return LeftOut(vendors[v], v in chosen, trading.get(v))
        checked = [_checked(r, evidence[v]) for r in matches[v].results]
        return Compared(vendors[v], trading[v], replace(matches[v], results=checked), evidence[v])

    return {v: result(v) for v in vendors}
