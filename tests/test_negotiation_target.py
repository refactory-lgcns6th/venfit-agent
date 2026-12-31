"""Negotiation targets per vendor, with a fixed model and mock T-17, T-29 and T-18."""

import asyncio
import json
from datetime import datetime, timedelta

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import RunContext
from venfit_agent.tools import negotiation_target
from venfit_agent.tools.negotiation_target import INSTRUCTIONS, propose_targets, writer
from venfit_agent.tools.rfq_mail import KST, DraftFailed

from .fakes.chat import FixedChatModel

SCOPE = RunContext(
    task_run_id="r",
    trace_id="trace",
    agent_id="negotiation",
    stage="COMPARE",
    purchase_request_id="pr-1",
    purchase_request_line_id="line-10",
)
SOURCE = "QUOTE_COMPARISON/cmp-1"
BASIS = [
    {"type": "MIN_QUOTE", "value": "85000.00", "source": SOURCE},
    {"type": "AVG_QUOTE", "value": "90000.00", "source": SOURCE},
    {"type": "PAST_PRICE", "value": "70.55", "source": "ERP_TRANSACTION"},
    {"type": "LEAD_TIME", "value": "2099-01-20", "source": SOURCE},
]
RANGE = {"minAmount": "85000.00", "maxAmount": "90000.00"}


def comparison():
    quotes = {"rv-1": ("가상볼트", "95000.00"), "rv-2": ("가상정밀", "99000.00")}
    return {
        "quoteComparisonId": "cmp-1",
        "basisQty": "1200.000",
        "rows": [
            {"rfqVendorId": vendor_id, "vendorName": name, "finalAmount": amount}
            for vendor_id, (name, amount) in quotes.items()
        ],
    }


def ok(data):
    return httpx.Response(200, json={"data": data})


def error(status, code):
    return httpx.Response(status, json={"error": {"code": code}})


@pytest.fixture
def run(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("token")
    monkeypatch.setattr("venfit_agent.clients.backend.FINISH_RETRY_DELAYS", (0, 0))

    def run(amounts=(87000,), vendors=("rv-1",), table=None, estimate=None, save=None):
        """estimate and save take the vendor. The last of amounts repeats."""
        amounts, asked, calls, saved = list(amounts), [], [], []

        def answer(messages):
            assert messages[0].text == INSTRUCTIONS
            asked.append(json.loads(messages[1].text))
            amount = amounts.pop(0) if amounts[1:] else amounts[0]
            if isinstance(amount, Exception):
                raise amount
            return AIMessage(content=json.dumps({"targetAmount": amount}))

        def backend(request):
            assert request.headers["X-Agent-Id"] == "negotiation"
            assert request.headers["X-Stage"] == "COMPARE"
            path = request.url.path.removeprefix("/tools/v1")
            calls.append((request.method, path))
            if request.method == "GET":
                return ok(table or comparison())
            _, _, vendor, tool = path.split("/")
            sent = json.loads(request.content)
            if tool == "negotiation-target-range":
                assert sent == {"quoteComparisonId": "cmp-1"}
                given = estimate(vendor) if estimate else {"targetRange": RANGE, "basis": BASIS}
                return given if isinstance(given, httpx.Response) else ok(given)
            saved.append((vendor, sent))
            done = ok({"draftVersionId": "v", "versionNo": 2})
            return (save and save(vendor, len(saved))) or done

        tools = ToolClient("http://backend:8081/tools/v1", token, httpx.MockTransport(backend))
        harness = writer(FixedChatModel(reply=answer))
        try:
            asyncio.run(propose_targets(harness, tools, SCOPE, "cmp-1", list(vendors)))
        except Exception as exc:
            return exc, asked, saved, calls
        return None, asked, saved, calls

    return run


def test_target_is_saved_with_the_backend_basis(run):
    failed, asked, saved, calls = run()
    assert failed is None
    assert calls == [
        ("GET", "/purchase-request-lines/line-10/comparisons"),
        ("POST", "/rfq-vendors/rv-1/negotiation-target-range"),
        ("POST", "/rfq-vendors/rv-1/negotiation-targets"),
    ]
    target = {
        "quoteComparisonId": "cmp-1",
        "basis": BASIS,
        "targetAmount": "87000.00",
        "targetDeliveryDate": "2099-01-20",
    }
    assert saved == [("rv-1", target)]
    # Numbers only, so no vendor is named. The past price is for the whole quantity.
    assert asked == [
        {
            "목표 금액 범위": {"최소": 85000, "최대": 90000},
            "이 업체의 현재 견적": 95000,
            "최저 견적": 85000,
            "평균 견적": 90000,
            "과거 거래 단가로 계산한 금액": 84660,
        }
    ]


@pytest.mark.parametrize("amount", [84999, 90001])
def test_amount_outside_the_range_is_asked_once_more(run, amount):
    failed, asked, saved, _ = run([amount, 85000])
    assert failed is None and len(asked) == 2
    assert "다시 고르는 이유" in asked[1]
    assert saved[0][1]["targetAmount"] == "85000.00"


def test_amount_outside_the_range_twice_is_left_to_the_buyer(run):
    failed, asked, saved, _ = run([80000])
    assert failed is None and len(asked) == 2
    assert "targetAmount" not in saved[0][1]
    assert saved[0][1]["targetDeliveryDate"] == "2099-01-20"


@pytest.mark.parametrize("given", [{}, {"targetRange": None}])
def test_no_range_means_no_amount_and_no_model_call(run, given):
    failed, asked, saved, _ = run(estimate=lambda _: given | {"basis": []})
    assert failed is None and not asked
    assert saved == [("rv-1", {"quoteComparisonId": "cmp-1", "basis": []})]


def test_single_amount_range_needs_no_model(run):
    only = {"minAmount": "85000.00", "maxAmount": "85000.00"}
    failed, asked, saved, _ = run(estimate=lambda _: {"targetRange": only, "basis": BASIS})
    assert failed is None and not asked
    assert saved[0][1]["targetAmount"] == "85000.00"


@pytest.mark.parametrize(("days", "kept"), [(-1, False), (0, False), (1, True)])
def test_delivery_date_must_be_after_today(run, days, kept):
    day = str(datetime.now(KST).date() + timedelta(days=days))
    basis = [{"type": "LEAD_TIME", "value": day, "source": SOURCE}]
    _, _, saved, _ = run(estimate=lambda _: {"targetRange": RANGE, "basis": basis})
    assert saved[0][1].get("targetDeliveryDate") == (day if kept else None)


def test_each_vendor_is_judged_by_its_own_quote(run):
    _, asked, _, _ = run(vendors=("rv-2",))
    assert asked[0]["이 업체의 현재 견적"] == 99000


def test_missing_current_quote_is_not_made_up(run):
    table = comparison()
    del table["rows"][0]["finalAmount"]
    _, asked, _, _ = run(table=table)
    assert "이 업체의 현재 견적" not in asked[0]


def test_replaced_comparison_stops_the_run(run):
    failed, asked, saved, calls = run(table=comparison() | {"quoteComparisonId": "cmp-2"})
    assert isinstance(failed, DraftFailed) and str(failed) == "REVIEW_VERSION_STALE"
    assert len(calls) == 1 and not asked and not saved


def test_one_failed_vendor_does_not_stop_the_others(run):
    def estimate(vendor):
        good = {"targetRange": RANGE, "basis": BASIS}
        return error(409, "REVIEW_VERSION_STALE") if vendor == "rv-1" else good

    failed, _, saved, _ = run(vendors=("rv-1", "rv-2", "rv-2"), estimate=estimate)
    assert [vendor for vendor, _ in saved] == ["rv-2"]
    assert (failed.status, str(failed)) == ("FAILED", "rv-1 REVIEW_VERSION_STALE")


def test_buyer_edit_is_not_overwritten(run):
    failed, asked, saved, _ = run(save=lambda *_: error(409, "VERSION_MISMATCH"))
    assert str(failed) == "rv-1 VERSION_MISMATCH"
    assert len(asked) == len(saved) == 1


def test_lost_save_is_sent_again_without_the_model(run):
    failed, asked, saved, _ = run(save=lambda _, n: error(503, None) if n < 3 else None)
    assert failed is None and len(asked) == 1
    assert len(saved) == 3 and saved[0] == saved[1] == saved[2]


@pytest.mark.parametrize(
    ("answer", "status", "reason"),
    [
        (RuntimeError("synthetic"), "FAILED", "rv-1 MODEL_ERROR"),
        (None, "STOPPED", "VALIDATION_FAILED"),
    ],
)
def test_model_failure_is_not_saved_as_missing_evidence(run, answer, status, reason):
    failed, asked, saved, _ = run([answer])
    assert (failed.status, str(failed)) == (status, reason)
    assert len(asked) == 1 and not saved


def test_model_that_never_answers_is_stopped(run, monkeypatch):
    async def silent(*args, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(FixedChatModel, "_agenerate", silent)
    monkeypatch.setattr(negotiation_target, "TIMEOUT", 0.01)
    failed, _, saved, _ = run()
    assert (failed.status, str(failed)) == ("STOPPED", "TIME_LIMIT")
    assert not saved
