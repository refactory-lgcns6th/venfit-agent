"""Negotiation mail from an approved target, with a fixed model and mock tools."""

import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import RunContext
from venfit_agent.harness.state import ToolError
from venfit_agent.tools import rfq_mail
from venfit_agent.tools.negotiation_mail import INSTRUCTIONS, draft_negotiation, writer
from venfit_agent.tools.rfq_mail import DraftFailed

from .fakes.chat import FixedChatModel

SCOPE = RunContext(
    task_run_id="r",
    trace_id="trace",
    agent_id="negotiation",
    stage="COMPARE",
    purchase_request_id="pr-1",
    purchase_request_line_id="line-10",
)
DRAFT = "/mail-drafts/d-1"
TARGETS = "/rfq-vendors/rv-1/negotiation-targets"
RFQ = "/rfq-vendors/rv-1/rfq"
TABLE = "/purchase-request-lines/line-10/comparisons"
GOOD = {
    "subject": "육각볼트 M10 견적 조건 협의 요청드립니다",
    "greeting": "안녕하세요. 보내 주신 견적을 잘 받았습니다. 아래 조건의 협의를 요청드립니다.",
    "closing": "검토 부탁드립니다. 감사합니다.",
}


def answers():
    """Synthetic T-36, T-37, T-35 and T-17 answers. Newest target first."""
    target = {
        "draftVersionId": "t-2",
        "versionNo": 2,
        "status": "DONE",
        "targetAmount": "87000.00",
        "targetDeliveryDate": "2099-01-20",
        "targetLeadDays": None,
        "approvedAt": "2027-01-01T01:00:00Z",
    }
    return {
        DRAFT: {
            "draftId": "d-1",
            "kind": "NEGOTIATION_MAIL",
            "rfqVendorId": "rv-1",
            "basisDraftVersionId": "t-2",
            "versionNo": 0,
            "subject": None,
            "body": None,
        },
        TARGETS: {
            "rfqVendorId": "rv-1",
            "vendorName": "가상볼트",
            "versions": [target, {"draftVersionId": "t-1", "status": "SUPERSEDED"}],
        },
        RFQ: {
            "snapshot": {
                "itemName": "육각볼트 M10",
                "erpItemCode": "ITEM-777",
                "qty": "1200.000",
                "uom": "EA",
            },
            "vendors": [{"rfqVendorId": "rv-1", "vendorName": "가상볼트"}],
        },
        TABLE: {
            "quoteComparisonId": "cmp-1",
            "basisQty": "1200.000",
            "rows": [
                {"rfqVendorId": "rv-2", "vendorName": "예시정밀", "finalAmount": "86000.00"},
                {
                    "rfqVendorId": "rv-1",
                    "vendorName": "가상볼트",
                    "finalAmount": "95000.00",
                    "inclusion": "INCLUDED",
                },
            ],
        },
    }


@pytest.fixture
def run(tmp_path):
    token = tmp_path / "token"
    token.write_text("token")

    def run(change=None, reply=lambda asked: GOOD, save=None):
        """change edits the tool answers. A Response in place of one is returned as it is."""
        data, asked, saved, read = answers(), [], [], []
        if change:
            change(data)

        def answer(messages):
            assert messages[0].text == INSTRUCTIONS
            asked.append(json.loads(messages[1].text))
            return AIMessage(content=json.dumps(reply(asked[-1])))

        def backend(request):
            assert request.headers["X-Agent-Id"] == "negotiation"
            assert request.headers["X-Stage"] == "COMPARE"
            assert request.headers["X-Pr-Line-Id"] == "line-10"
            path = request.url.path.removeprefix("/tools/v1")
            if request.method == "GET":
                read.append(path)
                found = data[path]
                if isinstance(found, httpx.Response):
                    return found
                return httpx.Response(200, json={"data": found})
            assert path == "/mail-drafts"
            saved.append(json.loads(request.content))
            return save or httpx.Response(200, json={"data": {"draftId": "d-1", "versionNo": 1}})

        tools = ToolClient("http://backend:8081/tools/v1", token, httpx.MockTransport(backend))
        work = draft_negotiation(
            writer(FixedChatModel(reply=answer)), tools, SCOPE, draft_id="d-1", target_id="t-2"
        )
        try:
            asyncio.run(work)
        except Exception as exc:
            return exc, asked, saved, read
        return None, asked, saved, read

    return run


def edit(path, **fields):
    return lambda data: data[path].update(fields)


def edit_target(**fields):
    return lambda data: data[TARGETS]["versions"][0].update(fields)


def quote(amount, **fields):
    return lambda data: data[TABLE]["rows"][1].update(finalAmount=amount, **fields)


def test_mail_carries_the_approved_amount_and_delivery(run):
    error, asked, saved, read = run()
    assert error is None
    assert read == [DRAFT, TARGETS, RFQ, TABLE]
    assert saved == [
        {
            "kind": "NEGOTIATION_MAIL",
            "rfqVendorId": "rv-1",
            "basisDraftVersionId": "t-2",
            "subject": GOOD["subject"],
            "body": """\
안녕하세요. 보내 주신 견적을 잘 받았습니다. 아래 조건의 협의를 요청드립니다.

- 품목: 육각볼트 M10
- 품목코드: ITEM-777
- 수량: 1,200 EA

협의를 요청드리는 조건
- 희망 금액: 87,000원 (위 수량 전체 기준)
- 희망 납기: 2099-01-20

위 조건이 가능한지 검토하신 뒤, 조건을 반영한 견적서를 PDF로 보내 주시기 바랍니다.

검토 부탁드립니다. 감사합니다.""",
            "attachments": [],
        }
    ]
    # The model sees no amount, date or other vendor.
    assert asked == [{"품목명": "육각볼트 M10", "업체 이름": "가상볼트"}]


@pytest.mark.parametrize("current", ["87000.00", "86999.00"])
def test_amount_the_vendor_already_meets_is_not_asked_for(run, current):
    # An amount in the mail would send a delivery-only request to the legal review.
    error, _, saved, _ = run(quote(current))
    assert error is None
    assert "원" not in saved[0]["body"].split("조건\n")[1].split("\n\n")[0]
    assert "- 희망 납기: 2099-01-20" in saved[0]["body"]


@pytest.mark.parametrize(
    "change",
    [
        quote("87001.00"),
        quote(None),
        lambda data: data[TABLE].update(rows=[]),
        # Low, but not a quote the backend compares.
        quote("80000.00", inclusion="REFERENCE_ONLY"),
        quote("80000.00", inclusion="HOLD"),
    ],
)
def test_amount_stays_when_the_quote_is_higher_or_unknown(run, change):
    error, _, saved, _ = run(change)
    assert error is None and "- 희망 금액: 87,000원" in saved[0]["body"]


def test_lead_days_are_written_with_or_without_a_date(run):
    _, _, saved, _ = run(edit_target(targetDeliveryDate=None, targetLeadDays=14))
    assert saved[0]["body"].count("희망 납기") == 1
    assert "- 희망 납기: 발주 후 14일 이내" in saved[0]["body"]
    _, _, saved, _ = run(edit_target(targetLeadDays=14))
    assert "- 희망 납기: 2099-01-20, 발주 후 14일 이내" in saved[0]["body"]


@pytest.mark.parametrize(
    "change",
    [
        edit_target(approvedAt=None),
        edit_target(draftVersionId="t-3"),
        edit(TARGETS, versions=[]),
        edit(DRAFT, basisDraftVersionId="t-1"),
        edit(DRAFT, basisDraftVersionId=None),
        edit(DRAFT, kind="REINQUIRY_MAIL"),
    ],
)
def test_target_that_is_not_the_latest_approved_one_writes_nothing(run, change):
    error, asked, saved, _ = run(change)
    assert isinstance(error, DraftFailed) and str(error) == "TARGET_NOT_APPROVED"
    assert not asked and not saved


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (edit_target(targetAmount=None), "VALIDATION_FAILED: targetAmount"),
        (edit_target(targetDeliveryDate=None), "VALIDATION_FAILED: targetDeliveryDate"),
        (lambda data: data[RFQ]["snapshot"].update(qty=None), "VALIDATION_FAILED: snapshot.qty"),
        (lambda data: data[RFQ]["vendors"][0].update(rfqVendorId="rv-2"), "VENDOR_MISMATCH"),
    ],
)
def test_missing_value_or_another_vendor_stops_before_the_model(run, change, reason):
    error, asked, saved, _ = run(change)
    assert isinstance(error, DraftFailed) and str(error) == reason
    assert not asked and not saved


def test_unverified_number_is_rewritten_once(run):
    bad = GOOD | {"closing": "10% 조정을 부탁드립니다."}
    error, asked, saved, _ = run(reply=lambda q: GOOD if "다시 쓰는 이유" in q else bad)
    assert error is None and len(asked) == 2 and len(saved) == 1
    error, asked, saved, _ = run(reply=lambda q: bad)
    assert str(error) == "MAIL_CHECK_FAILED" and len(asked) == 2 and not saved


def test_model_that_never_answers_is_stopped(run, monkeypatch):
    async def silent(*args, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(FixedChatModel, "_agenerate", silent)
    monkeypatch.setattr(rfq_mail, "TIMEOUT", 0.01)
    error, _, saved, _ = run()
    assert (error.status, str(error)) == ("STOPPED", "TIME_LIMIT") and not saved


@pytest.mark.parametrize("path", [DRAFT, TARGETS, RFQ, TABLE])
def test_refused_read_writes_nothing(run, path):
    refused = httpx.Response(403, json={"error": {"code": "ACTION_NOT_ALLOWED"}})
    error, asked, saved, _ = run(lambda data: data.update({path: refused}))
    assert isinstance(error, ToolError) and error.code == "ACTION_NOT_ALLOWED"
    assert not asked and not saved


@pytest.mark.parametrize(
    ("status", "code"), [(409, "TARGET_NOT_APPROVED"), (422, "VALIDATION_FAILED"), (503, None)]
)
def test_failed_save_is_not_sent_again(run, status, code):
    error, _, saved, _ = run(save=httpx.Response(status, json={"error": {"code": code}}))
    assert isinstance(error, ToolError) and error.code == code and len(saved) == 1
