"""Mail that asks a vendor again about its quotation, with a fixed model and mock T-35 and T-14."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import RunContext
from venfit_agent.harness.state import ToolError
from venfit_agent.tools.reinquiry_mail import (
    INSTRUCTIONS,
    QUESTIONS,
    draft_reinquiry,
    writer,
)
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
    "subject": "육각볼트 M10 견적 내용 확인 요청드립니다",
    "greeting": "안녕하세요. 보내 주신 견적에서 확인할 내용이 있어 연락드립니다.",
    "closing": "확인 부탁드립니다. 감사합니다.",
}


@pytest.fixture
def run(tmp_path):
    token = tmp_path / "token"
    token.write_text("token")

    def run(missing, reply=lambda asked: GOOD, change=None, save=None):
        rfq = json.loads(FIXTURE.read_text(encoding="utf-8"))
        rfq["vendors"] = rfq["vendors"][:1]
        if change:
            change(rfq)
        asked, saved = [], []

        def answer(messages):
            assert messages[0].text == INSTRUCTIONS
            asked.append(json.loads(messages[1].text))
            return AIMessage(content=json.dumps(reply(asked[-1])))

        def backend(request):
            assert request.headers["X-Agent-Id"] == "quotation"
            assert request.headers["X-Stage"] == "REPLY"
            assert request.headers["X-Pr-Line-Id"] == "line-10"
            if request.method == "GET":
                assert request.url.path == "/tools/v1/rfq-vendors/rv-1/rfq"
                return httpx.Response(200, json={"data": rfq})
            assert request.url.path == "/tools/v1/mail-drafts"
            saved.append(json.loads(request.content))
            return save or httpx.Response(200, json={"data": {"draftId": "d", "versionNo": 1}})

        tools = ToolClient("http://backend:8081/tools/v1", token, httpx.MockTransport(backend))
        work = draft_reinquiry(
            writer(FixedChatModel(reply=answer)), tools, SCOPE, "rv-1", list(missing)
        )
        try:
            asyncio.run(work)
        except Exception as exc:
            return exc, asked, saved
        return None, asked, saved

    return run


def test_mail_asks_only_about_the_chosen_fields(run):
    error, asked, saved = run(["deliveryDate", "finalAmount"])
    assert error is None
    assert saved == [
        {
            "kind": "REINQUIRY_MAIL",
            "rfqVendorId": "rv-1",
            "subject": GOOD["subject"],
            "body": """\
안녕하세요. 보내 주신 견적에서 확인할 내용이 있어 연락드립니다.

- 품목: 육각볼트 M10
- 품목코드: ITEM-777
- 요청 수량: 1,200 EA

확인이 필요한 항목
- 요청 수량 전체의 최종 금액
- 납기(납품일 또는 발주 후 소요 일수)

위 항목을 포함한 전체 견적서를 PDF로 다시 보내 주시기 바랍니다.

확인 부탁드립니다. 감사합니다.""",
            "attachments": [],
        }
    ]
    # The model sees no quantity, price, date or list of fields.
    assert asked == [{"품목명": "육각볼트 M10", "업체 이름": "가상볼트"}]


@pytest.mark.parametrize("name", QUESTIONS)
def test_every_field_has_its_question(run, name):
    _, _, saved = run([name])
    lines = saved[0]["body"].split("확인이 필요한 항목\n")[1].split("\n\n")[0]
    assert lines == f"- {QUESTIONS[name]}"


def test_fields_with_the_same_question_are_asked_once(run):
    _, _, saved = run(["deliveryDate", "deliveryRaw"])
    assert saved[0]["body"].count("- 납기") == 1


def test_unverified_number_is_rewritten_once(run):
    bad = GOOD | {"closing": "3일 안에 회신 부탁드립니다."}
    error, asked, saved = run(["moq"], lambda q: GOOD if "다시 쓰는 이유" in q else bad)
    assert error is None and len(asked) == 2 and len(saved) == 1

    error, asked, saved = run(["moq"], lambda q: bad)
    assert isinstance(error, DraftFailed) and str(error) == "MAIL_CHECK_FAILED"
    assert len(asked) == 2 and not saved


def test_missing_value_or_another_vendor_stops_before_the_model(run):
    error, asked, saved = run(["moq"], change=lambda rfq: rfq["snapshot"].update(qty=None))
    assert str(error) == "VALIDATION_FAILED: snapshot.qty" and not asked and not saved

    error, asked, saved = run(
        ["moq"], change=lambda rfq: rfq["vendors"][0].update(rfqVendorId="rv-2")
    )
    assert str(error) == "VENDOR_MISMATCH" and not asked and not saved


def test_refused_save_is_not_sent_again(run):
    refused = httpx.Response(409, json={"error": {"code": "LINE_CLOSED"}})
    error, _, saved = run(["moq"], save=refused)
    assert isinstance(error, ToolError) and error.code == "LINE_CLOSED" and len(saved) == 1
