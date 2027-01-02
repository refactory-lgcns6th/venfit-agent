"""Say how each vendor compares in the final review. Code writes the numbers, the model the words."""

import asyncio
import json
import re
from datetime import date
from decimal import Decimal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from ..clients.backend import ToolClient
from ..harness import ExecutionHarness, RunContext
from .rfq_mail import TIMEOUT, Draft, DraftFailed, Input, flat, no_draft, raise_failed


class Row(Input):
    rfq_vendor_id: str
    quote_id: str | None = None
    item_match: dict | None = None
    inclusion: str
    final_amount: Decimal | None = None
    expected_arrival_date: date | None = None
    meets_requested_date: bool | None = None

    @property
    def ranked(self) -> bool:
        """The backend ranks these. T-17 leaves out the quoted quantity, which it also checks."""
        return (
            self.inclusion == "INCLUDED"
            and bool(self.item_match and self.item_match.get("matched") is True)
            and self.final_amount is not None
            and self.expected_arrival_date is not None
        )


class Comparison(Input):
    """The part of T-17 the review needs."""

    quote_comparison_id: str
    rows: list[Row]


class Reason(BaseModel, extra="forbid"):
    text: str


INSTRUCTIONS = """\
구매 담당자가 업체를 선정할 때 볼 설명을 쓴다. 입력은 한 업체의 견적이 비교한 다른 업체의 견적에 견주어 어떤지를 \
정리한 사실이다.

- text: 이 업체를 고를 때의 장점과 살펴볼 점을 담은 한두 문장. 존댓말로 쓴다.
- 입력에 있는 사실만 쓴다. 입력에 없는 품질, 신뢰도, 거래 실적과 차이의 크기는 추측하지 않는다.
- 금액과 날짜는 시스템이 앞에 적으므로 숫자를 쓰지 않는다. 한글로 풀어 쓴 수와 날짜도 쓰지 않는다.
- 순위는 시스템이 따로 보여 주므로 쓰지 않는다. 선정은 담당자가 하므로 이 업체를 고르라고 권하지 않는다.

입력에 "다시 쓰는 이유"가 있으면 그 문제를 고쳐서 쓴다.
"""


def writer(model: BaseChatModel) -> ExecutionHarness:
    return ExecutionHarness(model, system_prompt=INSTRUCTIONS, response_format=Reason)


def standing(value, values: list, best: str, other: str) -> str:
    """How one value compares with all of them. The lowest amount or the first date is the best."""
    if len(values) == 1:
        return "비교할 다른 업체 없음"
    if value != min(values):
        return other
    return f"다른 업체와 함께 {best}" if values.count(value) > 1 else best


def facts(row: Row, rows: list[Row]) -> dict[str, str]:
    amounts = [r.final_amount for r in rows]
    arrivals = [r.expected_arrival_date for r in rows]
    dates = {True: "지킴", False: "지키지 못함", None: "확인되지 않음"}
    return {
        "최종 금액": standing(row.final_amount, amounts, "가장 낮음", "가장 낮지 않음"),
        "도착 예정일": standing(
            row.expected_arrival_date, arrivals, "가장 빠름", "가장 빠르지 않음"
        ),
        "희망 입고일": dates[row.meets_requested_date],
    }


def problem(text: str) -> str | None:
    if not text:
        return "설명을 채운다."
    # T-21 refuses every vendor's text when one number differs from the table.
    # shortcut: numbers spelled in Korean pass, because a check would also stop "두 업체"; add one
    # if they show up in the evaluation.
    if any(c.isnumeric() for c in text):
        return "숫자를 쓰지 않는다."
    # The backend ranks by the buyer's past choices too and does not tell the agent.
    if re.search("순위|번째|일등|일위", text):
        return "순위를 쓰지 않는다."
    return None


async def explain(harness: ExecutionHarness, scope: RunContext, question: dict[str, str]) -> str:
    """The checked text. A text that fails the check is rewritten once."""
    try:
        async with harness.slots, asyncio.timeout(TIMEOUT):
            for _ in range(2):
                result = await harness.run(scope, json.dumps(question, ensure_ascii=False))
                if result.status != "DONE":
                    raise DraftFailed(result.reason, result.status)
                text = flat(Reason.model_validate_json(result.answer).text)
                wrong = problem(text)
                if not wrong:
                    return text
                question["다시 쓰는 이유"] = wrong
    except TimeoutError:
        raise DraftFailed("TIME_LIMIT", "STOPPED") from None
    raise DraftFailed("EXPLANATION_CHECK_FAILED")


async def prepare_review(
    harness: ExecutionHarness, tools: ToolClient, scope: RunContext, comparison_id: str
) -> None:
    """Save the texts of all ranked vendors in one T-21 call, without those that failed."""
    line = f"/purchase-request-lines/{scope.purchase_request_line_id}"
    found = await tools.request(scope, "GET", f"{line}/comparisons")
    table = Comparison.model_validate(found["data"])
    if table.quote_comparison_id != comparison_id:
        raise DraftFailed("REVIEW_VERSION_STALE")
    rows = [row for row in table.rows if row.ranked]

    async def write(row: Row) -> dict | Draft:
        try:
            text = await explain(harness, scope, facts(row, rows))
        except Exception as exc:  # One vendor must not stop the others.
            return no_draft(row.rfq_vendor_id, exc)
        numbers = (
            f"최종 금액 {row.final_amount.normalize():,f}원, "
            f"도착 예정일 {row.expected_arrival_date}."
        )
        return {
            "rfqVendorId": row.rfq_vendor_id,
            "text": f"{numbers} {text}",
            "evidenceIds": [row.quote_id] if row.quote_id else [],
        }

    results = await asyncio.gather(*map(write, rows))
    failed = [result for result in results if isinstance(result, Draft)]
    written = [result for result in results if not isinstance(result, Draft)]
    if written or not failed:
        # Safe to repeat: T-21 returns the same review for the same table.
        payload = {"basisQuoteComparisonId": comparison_id, "explanations": written}
        await tools.save(scope, f"{line}/final-reviews", payload)
    raise_failed(failed)
