"""Propose a target per vendor. The model picks an amount in the backend's range, code the rest."""

import asyncio
import json
from datetime import date, datetime
from decimal import Decimal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel
from pydantic.alias_generators import to_camel

from ..clients.backend import ToolClient
from ..harness import ExecutionHarness, RunContext
from .rfq_mail import KST, TIMEOUT, Draft, DraftFailed, Input, no_draft, raise_failed


class Row(Input):
    rfq_vendor_id: str
    final_amount: Decimal | None = None
    inclusion: str | None = None


class Comparison(Input):
    """The part of T-17 the target needs."""

    quote_comparison_id: str
    basis_qty: Decimal
    rows: list[Row]


class Range(Input):
    min_amount: Decimal
    max_amount: Decimal


class Estimate(Input):
    """T-29. No range means there is too little evidence for an amount."""

    target_range: Range | None = None
    basis: list[dict]


class Choice(BaseModel, extra="forbid", alias_generator=to_camel):
    target_amount: int


INSTRUCTIONS = """\
구매 담당자가 업체와 협상할 목표 금액을 고른다. 입력은 모두 요청 수량 전체의 금액이고 단위는 원이다.

- targetAmount: 목표 금액 범위의 최소 이상, 최대 이하인 정수.
- 낮을수록 구매자에게 유리하지만, 이 업체의 현재 견적과 차이가 크면 업체가 받아들이기 어렵다. 둘을 함께 보고 고른다.
- 과거 거래 단가로 계산한 금액은 이 업체가 실제로 거래한 가격이므로, 있으면 최저·평균 견적보다 먼저 참고한다. \
다만 최저 견적보다 크게 낮으면 오래된 단가일 수 있으므로 최저 견적에 가깝게 고른다.
- 입력에 없는 값은 추측하지 않는다.

입력에 "다시 고르는 이유"가 있으면 그 문제를 고쳐서 고른다.
"""


def writer(model: BaseChatModel) -> ExecutionHarness:
    return ExecutionHarness(model, system_prompt=INSTRUCTIONS, response_format=Choice)


async def choose(
    harness: ExecutionHarness,
    scope: RunContext,
    limits: Range,
    facts: dict[str, Decimal | str | None],
) -> int | None:
    """An amount in the range. Two answers outside it leave the amount to the buyer."""
    low, high = int(limits.min_amount), int(limits.max_amount)
    question = {"목표 금액 범위": {"최소": low, "최대": high}} | {
        name: int(Decimal(amount)) for name, amount in facts.items() if amount is not None
    }
    try:
        async with harness.slots, asyncio.timeout(TIMEOUT):
            for _ in range(2):
                result = await harness.run(scope, json.dumps(question, ensure_ascii=False))
                if result.status != "DONE":
                    raise DraftFailed(result.reason, result.status)
                amount = Choice.model_validate_json(result.answer).target_amount
                if low <= amount <= high:
                    return amount
                question["다시 고르는 이유"] = f"{amount}은 목표 금액 범위 밖이다."
    except TimeoutError:
        raise DraftFailed("TIME_LIMIT", "STOPPED") from None
    return None


async def propose_targets(
    harness: ExecutionHarness,
    tools: ToolClient,
    scope: RunContext,
    comparison_id: str,
    vendor_ids: list[str],
) -> None:
    """Save one proposal per vendor. Saved ones stay when another vendor fails."""
    path = f"/purchase-request-lines/{scope.purchase_request_line_id}/comparisons"
    table = Comparison.model_validate((await tools.request(scope, "GET", path))["data"])
    if table.quote_comparison_id != comparison_id:
        raise DraftFailed("REVIEW_VERSION_STALE")
    quotes = {row.rfq_vendor_id: row.final_amount for row in table.rows}

    async def propose(vendor_id: str) -> Draft | None:
        path = f"/rfq-vendors/{vendor_id}/negotiation-target"
        target = {"quoteComparisonId": comparison_id}
        try:
            found = await tools.request(scope, "POST", f"{path}-range", payload=target)
            estimate = Estimate.model_validate(found["data"])
            # The backend refuses a basis that differs from its own, so it goes back as it came.
            target["basis"] = estimate.basis
            basis = {entry["type"]: entry["value"] for entry in estimate.basis}

            if limits := estimate.target_range:
                amount = limits.min_amount
                if amount != limits.max_amount:
                    past = basis.get("PAST_PRICE")
                    facts = {
                        "이 업체의 현재 견적": quotes.get(vendor_id),
                        "최저 견적": basis.get("MIN_QUOTE"),
                        "평균 견적": basis.get("AVG_QUOTE"),
                        "과거 거래 단가로 계산한 금액": past and Decimal(past) * table.basis_qty,
                    }
                    amount = await choose(harness, scope, limits, facts)
                if amount is not None:
                    target["targetAmount"] = f"{amount:.2f}"

            arrival = basis.get("LEAD_TIME")
            if arrival and date.fromisoformat(arrival) > datetime.now(KST).date():
                target["targetDeliveryDate"] = arrival

            # Safe to repeat: T-18 returns the stored version for the same proposal.
            await tools.save(scope, f"{path}s", target)
        except Exception as exc:  # One vendor must not stop the others.
            return no_draft(vendor_id, exc)

    results = await asyncio.gather(*map(propose, dict.fromkeys(vendor_ids)))
    raise_failed([failed for failed in results if failed])
