"""Reminder and notice mail per vendor, with a fixed model and mock T-35 and T-14."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import RunContext
from venfit_agent.tools import followup_mail
from venfit_agent.tools.rfq_mail import DraftFailed

from .fakes.chat import FixedChatModel

FIXTURE = Path(__file__).parent / "fixtures/rfq.json"
SCOPE = RunContext(
    task_run_id="r",
    trace_id="trace",
    agent_id="quotation",
    stage="REPLY",
    purchase_request_id="pr-1",
    purchase_request_line_id="line-10",
)
GOOD = {
    "subject": "육각볼트 M10 관련 안내드립니다",
    "greeting": "안녕하세요. 견적요청 건으로 연락드립니다.",
    "closing": "감사합니다.",
}
REASON = "3공장 증설 계획 취소"
KINDS = ["REMINDER_MAIL", "NOTICE_MAIL"]


@pytest.fixture
def run(tmp_path):
    token = tmp_path / "token"
    token.write_text("token")

    def run(kind, reply=lambda asked: GOOD, change=None, save=None, ids=("rv-1", "rv-2", "rv-3")):
        """change(vendor, snapshot) edits one vendor's T-35 answer."""
        reads, asked, saved = [], [], []
        reminder = kind == "REMINDER_MAIL"

        def answer(messages):
            wanted = followup_mail.REMINDER if reminder else followup_mail.NOTICE
            assert messages[0].text == wanted
            asked.append(json.loads(messages[1].text))
            return AIMessage(content=json.dumps(reply(asked[-1])))

        def backend(request):
            if request.method == "GET":
                vendor_id = request.url.path.split("/")[-2]
                reads.append(vendor_id)
                rfq = json.loads(FIXTURE.read_text(encoding="utf-8"))
                [vendor] = [v for v in rfq["vendors"] if v["rfqVendorId"] == vendor_id]
                vendor["replyDeadline"] = "2099-01-08T15:00:00Z"
                if change:
                    change(vendor, rfq["snapshot"])
                return httpx.Response(200, json={"data": rfq | {"vendors": [vendor]}})
            assert request.url.path == "/tools/v1/mail-drafts"
            saved.append(json.loads(request.content))
            if save and (response := save(saved[-1])):
                return response
            return httpx.Response(200, json={"data": {"draftId": "d", "versionNo": 1}})

        tools = ToolClient("http://backend:8081/tools/v1", token, httpx.MockTransport(backend))
        model = FixedChatModel(reply=answer)
        if reminder:
            harness = followup_mail.reminder_writer(model)
            work = followup_mail.draft_reminders(harness, tools, SCOPE, list(ids))
        else:
            harness = followup_mail.notice_writer(model)
            work = followup_mail.draft_notices(harness, tools, SCOPE, list(ids), REASON)
        error = None
        try:
            asyncio.run(work)
        except DraftFailed as exc:
            error = str(exc)
        return error, reads, asked, saved

    return run


def test_reminder_repeats_the_vendors_own_deadline(run):
    def change(vendor, snapshot):
        if vendor["rfqVendorId"] == "rv-2":
            vendor["replyDeadline"] = "2099-02-01T09:00:00Z"

    error, _, _, saved = run("REMINDER_MAIL", change=change)
    assert error is None
    mails = {mail["rfqVendorId"]: mail for mail in saved}
    assert len(saved) == len(mails) == 3
    # UTC 15:00 is the next day in Korea.
    assert mails["rv-1"] == {
        "kind": "REMINDER_MAIL",
        "rfqVendorId": "rv-1",
        "subject": GOOD["subject"],
        "body": """\
안녕하세요. 견적요청 건으로 연락드립니다.

- 품목: 육각볼트 M10
- 품목코드: ITEM-777
- 수량: 1,200 EA
- 회신 기한: 2099-01-09 00:00 (한국 시간)

회신 기한까지 귀사 양식의 견적서를 PDF로 보내 주시기 바랍니다.

감사합니다.""",
        "attachments": [],
    }
    assert "회신 기한: 2099-02-01 18:00 (한국 시간)" in mails["rv-2"]["body"]


def test_notice_carries_the_buyers_reason_as_written(run):
    # A closed RFQ may have no deadline, and the notice does not need one.
    error, _, _, saved = run("NOTICE_MAIL", change=lambda v, _: v.update(replyDeadline=None))
    assert error is None and len(saved) == 3
    [mail] = [mail for mail in saved if mail["rfqVendorId"] == "rv-1"]
    assert mail == {
        "kind": "NOTICE_MAIL",
        "rfqVendorId": "rv-1",
        "subject": GOOD["subject"],
        "body": """\
안녕하세요. 견적요청 건으로 연락드립니다.

- 품목: 육각볼트 M10
- 품목코드: ITEM-777
- 수량: 1,200 EA
- 사유: 3공장 증설 계획 취소

위 품목의 구매 진행이 취소되었습니다. 견적서는 더 보내지 않으셔도 됩니다.

감사합니다.""",
        "attachments": [],
    }


@pytest.mark.parametrize("kind", KINDS)
def test_model_sees_only_the_item_and_the_vendor(run, kind):
    _, _, asked, _ = run(kind)
    assert sorted(asked, key=lambda q: q["업체 이름"]) == [
        {"품목명": "육각볼트 M10", "업체 이름": name}
        for name in ("가상볼트", "가상볼트산업", "예시정밀")
    ]


def test_reminder_after_the_deadline_stops_before_the_model(run):
    def change(vendor, snapshot):
        if vendor["rfqVendorId"] == "rv-1":
            vendor["replyDeadline"] = "2026-01-01T09:00:00Z"

    error, _, asked, saved = run("REMINDER_MAIL", change=change)
    assert error == "rv-1 VALIDATION_FAILED: vendors.0.replyDeadline"
    assert "가상볼트" not in [q["업체 이름"] for q in asked]
    assert sorted(mail["rfqVendorId"] for mail in saved) == ["rv-2", "rv-3"]


@pytest.mark.parametrize("kind", KINDS)
def test_unverified_text_is_rewritten_once_then_fails_alone(run, kind):
    bad = GOOD | {"closing": "3일 안에 회신 부탁드립니다."}
    error, _, asked, saved = run(kind, lambda q: bad if q["업체 이름"] == "예시정밀" else GOOD)
    assert error == "rv-3 MAIL_CHECK_FAILED"
    assert len(asked) == 4 and sorted(m["rfqVendorId"] for m in saved) == ["rv-1", "rv-2"]


@pytest.mark.parametrize("kind", KINDS)
def test_refused_save_is_not_sent_again_and_repeated_ids_are_read_once(run, kind):
    refused = httpx.Response(409, json={"error": {"code": "ALREADY_SENT"}})
    error, reads, _, saved = run(kind, save=lambda _: refused, ids=("rv-1", "rv-1"))
    assert error == "rv-1 ALREADY_SENT" and reads == ["rv-1"] and len(saved) == 1
