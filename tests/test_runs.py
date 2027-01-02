"""R-02: accept once, answer at once, and always report the result through T-34."""

import asyncio
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from venfit_agent import runs
from venfit_agent.clients import backend
from venfit_agent.harness.model import bedrock_client
from venfit_agent.log import setup_logging
from venfit_agent.main import app
from venfit_agent.service import verify_caller
from venfit_agent.tools import (
    embedding,
    final_review,
    followup_mail,
    item_search,
    legal_review,
    negotiation_mail,
    negotiation_target,
    rfq_mail,
)
from venfit_agent.tools.recommendation import Steps
from venfit_agent.tools.reinquiry_mail import writer

from .fakes.chat import FixedChatModel
from .fakes.titan import Titan

ID = str(uuid4())
COMPARE = {"task": "QUOTE_COMPARE", "input": {"quoteId": ID}}
# Synthetic input for every task name in R-02.
INPUTS = {
    "VENDOR_RECOMMEND": {"evalRunId": ID, "itemName": "볼밸브"},
    "RECOMMEND_MORE": {"evalRunId": ID, "shownRound": 1},
    "RECOMMEND_RERUN": {"evalRunId": ID},
    "EVIDENCE_COLLECT": {"evalRunId": ID, "targets": [{"vendor": "sample"}]},
    "RFQ_DRAFT": {"rfqId": ID, "rfqVendorIds": [ID]},
    "REMINDER_DRAFT": {"rfqVendorIds": [ID]},
    "REINQUIRY_DRAFT": {"draftId": ID, "rfqVendorId": ID, "missingFields": ["deliveryDate"]},
    "NOTICE_DRAFT": {"draftIds": [ID], "rfqVendorIds": [ID], "reason": "요청 취소"},
    "QUOTE_COMPARE": {"quoteId": ID},
    "NEGO_TARGET": {"rfqVendorIds": [ID], "quoteComparisonId": ID},
    "NEGOTIATION_DRAFT": {"draftId": ID, "draftVersionId": ID},
    "LEGAL_REVIEW": {"draftId": ID, "versionNo": 1, "payloadHash": "sample"},
    "FINAL_REVIEW": {"quoteComparisonId": ID},
}


def wait_until(done):
    deadline = time.monotonic() + 5
    while not done():
        assert time.monotonic() < deadline
        time.sleep(0.01)


class Tools:
    """The backend's tool API on loopback. Records calls; T-17 can be held open."""

    def __init__(self):
        self.calls, self.compare = [], (200, {"data": {}})
        self.rfq = {}  # T-35, or T-28 for a recommendation
        self.read_status = 200
        self.reads = {}  # path -> (status, data), for a read that differs from the rest
        self.finish, self.finish_delay = [200], 0  # The last status repeats.
        self.open = threading.Event()
        self.open.set()

        class Api(BaseHTTPRequestHandler):
            def do_POST(handler):
                body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
                self.calls.append((handler.path.removeprefix("/tools/v1"), handler.headers, body))
                if handler.path.endswith("/finish"):
                    time.sleep(self.finish_delay)
                    status = self.finish.pop(0) if self.finish[1:] else self.finish[0]
                    answer = {"data": {}}
                else:
                    self.open.wait(5)
                    status, answer = self.compare
                try:
                    handler.send_response(status)
                    handler.end_headers()
                    handler.wfile.write(json.dumps(answer).encode())
                except OSError:
                    pass  # The agent cancelled the call.

            def do_GET(handler):
                path = handler.path.removeprefix("/tools/v1")
                self.calls.append((path, handler.headers, None))
                status, data = self.reads.get(path, (self.read_status, self.rfq))
                handler.send_response(status)
                handler.end_headers()
                handler.wfile.write(json.dumps({"data": data}).encode())

            do_PUT = do_POST

            def log_message(handler, *args): ...

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Api)
        self.url = f"http://127.0.0.1:{self.server.server_port}/tools/v1"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def wait_for(self, count):
        wait_until(lambda: len(self.calls) >= count)

    def finishes(self):
        return [body for path, _, body in self.calls if path.endswith("/finish")]


@pytest.fixture
def tools(monkeypatch, tmp_path):
    tools = Tools()
    (tmp_path / "token").write_text("tool-token")
    monkeypatch.setenv("TOOL_API_URL", tools.url)
    monkeypatch.setenv("TOOL_API_TOKEN_FILE", str(tmp_path / "token"))
    monkeypatch.setattr(backend, "FINISH_RETRY_DELAYS", (0, 0))
    monkeypatch.setitem(app.dependency_overrides, verify_caller, lambda: None)
    yield tools
    tools.open.set()
    tools.server.shutdown()
    tools.server.server_close()


def body(**changes):
    return {
        "taskRunId": str(uuid4()),
        "purchaseRequestId": str(uuid4()),
        "purchaseRequestLineId": str(uuid4()),
        "resume": False,
    } | (COMPARE | changes)


def post(client, run):
    return client.post("/agent/v1/runs", json=run)


def code(response):
    return response.status_code, response.json()["error"]["code"]


def test_compare_answers_before_the_work_ends_then_reports_done(tools):
    run = body()
    tools.open.clear()
    with TestClient(app) as client:
        response = post(client, run)
        assert (response.status_code, response.json()) == (202, {"taskRunId": run["taskRunId"]})
        assert response.headers["X-Trace-Id"]
        tools.wait_for(1)
        assert not tools.finishes()
        tools.open.set()
    line = run["purchaseRequestLineId"]
    assert [(path, sent) for path, _, sent in tools.calls] == [
        (f"/purchase-request-lines/{line}/comparisons", {}),
        (f"/runs/{run['taskRunId']}/finish", {"status": "DONE", "reason": None}),
    ]
    for _, headers, _ in tools.calls:
        assert headers["Authorization"] == "Bearer tool-token"
        assert (headers["X-Agent-Id"], headers["X-Run-Id"]) == ("quotation", run["taskRunId"])
        assert (headers["X-Pr-Id"], headers["X-Pr-Line-Id"]) == (run["purchaseRequestId"], line)
        assert headers["X-Stage"] == "COMPARE"


@pytest.mark.parametrize(
    ("status", "answer", "reason"),
    [
        (409, {"error": {"code": "NO_VALID_QUOTE"}}, "NO_VALID_QUOTE"),
        (502, "bad gateway", "HTTP_502"),
        (200, ["no envelope"], "ValueError"),
    ],
)
def test_failed_work_reports_the_reason(tools, status, answer, reason):
    tools.compare = status, answer
    with TestClient(app) as client:
        assert post(client, body()).status_code == 202
    assert tools.finishes() == [{"status": "FAILED", "reason": reason}]


def test_same_run_starts_once_while_running_and_after_it_ends(tools):
    run = body()
    tools.open.clear()
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
        tools.wait_for(1)
        assert post(client, run).status_code == 202
        assert post(client, run | {"resume": True}).status_code == 202
        tools.open.set()
        tools.wait_for(2)
        assert post(client, run).json() == {"taskRunId": run["taskRunId"]}
    assert len(tools.calls) == 2


def test_simultaneous_copies_of_a_run_start_once(tools):
    run = body()
    tools.open.clear()
    with TestClient(app) as client, ThreadPoolExecutor(10) as pool:
        answers = list(pool.map(lambda _: post(client, run).status_code, range(10)))
        tools.open.set()
    assert answers == [202] * 10
    assert len(tools.calls) == 2


def test_resume_without_a_running_task_is_409(tools):
    with TestClient(app) as client:
        assert code(post(client, body(resume=True))) == (409, "NOT_RESUMABLE")
    assert not tools.calls


@pytest.mark.parametrize("task", INPUTS)
def test_every_task_checks_its_input_and_unsupported_ones_are_refused(tools, monkeypatch, task):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    given = INPUTS[task]
    bad = [{}, given | {"extra": 1}] + [given | {name: None} for name in given]
    bad += [given | {name: []} for name, value in given.items() if isinstance(value, list)]
    with TestClient(app) as client:
        for wrong in bad:
            assert code(post(client, body(task=task, input=wrong))) == (422, "VALIDATION_FAILED")
        assert not tools.calls
        response = post(client, body(task=task, input=given))
    if task in runs.WORK:
        assert response.status_code == 202
    else:
        assert code(response) == (422, "VALIDATION_FAILED")
        assert "지원하지 않는" in response.json()["error"]["message"]
        assert not tools.calls


# Synthetic T-35 answer.
RFQ = {
    "snapshot": {"itemName": "볼트", "erpItemCode": "ITEM-1", "qty": 5, "uom": "EA"},
    "vendors": [{"rfqVendorId": ID, "vendorName": "가상볼트"}],
}


def reinquiry(*fields):
    given = INPUTS["REINQUIRY_DRAFT"] | {"missingFields": list(fields)}
    return body(task="REINQUIRY_DRAFT", input=given)


def test_reinquiry_reads_the_rfq_and_saves_one_draft(tools, monkeypatch):
    mail = {"subject": "견적 확인 요청", "greeting": "안녕하세요.", "closing": "감사합니다."}
    model = FixedChatModel(reply=lambda _: AIMessage(content=json.dumps(mail)))
    monkeypatch.setattr(runs, "reinquiry_writer", lambda: writer(model))
    tools.rfq = RFQ
    run = reinquiry("moq")
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    assert [path for path, _, _ in tools.calls] == [
        f"/rfq-vendors/{ID}/rfq",
        "/mail-drafts",
        f"/runs/{run['taskRunId']}/finish",
    ]
    assert {headers["X-Stage"] for _, headers, _ in tools.calls} == {"REPLY"}
    assert "- 최소 주문 수량" in tools.calls[1][2]["body"]
    assert tools.finishes() == [{"status": "DONE", "reason": None}]


@pytest.mark.parametrize(
    ("reply", "status", "reason"),
    [
        ({"greeting": "3일 안에 회신 바랍니다."}, "FAILED", "MAIL_CHECK_FAILED"),
        # The harness stops a run whose answer breaks the format. T-34 has its own status for it.
        ({"greeting": None}, "STOPPED", "VALIDATION_FAILED"),
    ],
)
def test_reinquiry_reports_why_there_is_no_draft(tools, monkeypatch, reply, status, reason):
    mail = {"subject": "견적 확인 요청", "closing": "감사합니다."} | reply
    model = FixedChatModel(reply=lambda _: AIMessage(content=json.dumps(mail)))
    monkeypatch.setattr(runs, "reinquiry_writer", lambda: writer(model))
    tools.rfq = RFQ
    with TestClient(app) as client:
        assert post(client, reinquiry("moq")).status_code == 202
        assert code(post(client, reinquiry("price"))) == (422, "VALIDATION_FAILED")
    assert tools.finishes() == [{"status": status, "reason": reason}]


def test_reinquiry_ends_when_the_model_never_answers(tools, monkeypatch):
    class SilentModel(FixedChatModel):
        async def _agenerate(self, *args, **kwargs):
            await asyncio.Event().wait()

    model = SilentModel(reply=lambda _: None)
    monkeypatch.setattr(runs, "reinquiry_writer", lambda: writer(model))
    monkeypatch.setattr(rfq_mail, "TIMEOUT", 0.01)
    tools.rfq = RFQ
    with TestClient(app) as client:
        assert post(client, reinquiry("moq")).status_code == 202
    assert tools.finishes() == [{"status": "STOPPED", "reason": "TIME_LIMIT"}]
    assert not [path for path, _, _ in tools.calls if path == "/mail-drafts"]


VENDORS = {str(uuid4()): name for name in ("가상볼트", "가상정밀", "예시산업")}
MAIL = {"subject": "견적 요청", "greeting": "안녕하세요.", "closing": "감사합니다."}


@pytest.fixture
def rfq_draft(tools, monkeypatch):
    """An RFQ_DRAFT run for three vendors. reply(vendor name) is the model's answer."""
    tools.compare = 200, {"data": {"draftId": ID}}
    snapshot = RFQ["snapshot"] | {"requestedDeliveryDate": "2027-01-20"}
    for vendor_id, name in VENDORS.items():
        vendor = {
            "rfqVendorId": vendor_id,
            "vendorName": name,
            "replyDeadline": "2027-01-08T09:00:00Z",
        }
        data = {"snapshot": snapshot, "vendors": [vendor]}
        tools.reads[f"/rfq-vendors/{vendor_id}/rfq"] = 200, data

    def start(reply=lambda name: MAIL, model=FixedChatModel):
        def answer(messages):
            name = json.loads(messages[1].text)["업체 이름"]
            return AIMessage(content=json.dumps(reply(name)))

        fixed = model(reply=answer)
        monkeypatch.setattr(runs, "rfq_writer", lambda: rfq_mail.writer(fixed))
        return body(task="RFQ_DRAFT", input={"rfqId": ID, "rfqVendorIds": list(VENDORS)})

    return start


def saved_vendors(tools):
    return sorted(sent["rfqVendorId"] for path, _, sent in tools.calls if path == "/mail-drafts")


def test_rfq_draft_reads_each_rfq_and_saves_one_draft_per_vendor(tools, rfq_draft):
    run = rfq_draft()
    run["input"]["rfqVendorIds"] *= 2
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
        wait_until(tools.finishes)
        assert post(client, run).status_code == 202
    paths = [path for path, _, _ in tools.calls]
    assert sorted(paths[:3]) == sorted(f"/rfq-vendors/{v}/rfq" for v in VENDORS)
    assert paths[3:] == ["/mail-drafts"] * 3 + [f"/runs/{run['taskRunId']}/finish"]
    assert saved_vendors(tools) == sorted(VENDORS)
    assert {sent["kind"] for path, _, sent in tools.calls if path == "/mail-drafts"} == {"RFQ_MAIL"}
    for _, headers, _ in tools.calls:
        assert (headers["X-Agent-Id"], headers["X-Stage"]) == ("quotation", "RFQ")
    assert tools.finishes() == [{"status": "DONE", "reason": None}]


def test_rfq_draft_keeps_the_other_drafts_and_names_each_failed_vendor(tools, rfq_draft):
    missing, refused, good = VENDORS
    tools.reads[f"/rfq-vendors/{missing}/rfq"] = 404, None
    run = rfq_draft(
        lambda name: (
            MAIL | {"closing": "3일 안에 부탁드립니다."} if name == VENDORS[refused] else MAIL
        )
    )
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    assert saved_vendors(tools) == [good]
    reason = f"{missing} HTTP_404, {refused} MAIL_CHECK_FAILED"
    assert tools.finishes() == [{"status": "FAILED", "reason": reason}]


def test_rfq_draft_does_not_ask_the_model_about_an_unusable_rfq(tools, rfq_draft):
    first, second, third = VENDORS
    reads = tools.reads
    reads[f"/rfq-vendors/{first}/rfq"] = reads[f"/rfq-vendors/{second}/rfq"]
    reads[f"/rfq-vendors/{third}/rfq"] = 200, {"vendors": []}
    asked = []
    run = rfq_draft(lambda name: asked.append(name) or MAIL)
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    assert asked == [VENDORS[second]]
    [report] = tools.finishes()
    assert report["status"] == "FAILED"
    assert f"{first} VENDOR_MISMATCH" in report["reason"]
    assert f"{third} VALIDATION_FAILED" in report["reason"]


class PartlySilentModel(FixedChatModel):
    """Never answers for the vendors in silent."""

    silent: tuple[str, ...] = ()

    async def _agenerate(self, messages, *args, **kwargs):
        if json.loads(messages[1].text)["업체 이름"] in self.silent:
            await asyncio.Event().wait()
        return await super()._agenerate(messages, *args, **kwargs)


def test_rfq_draft_stops_only_the_vendor_whose_mail_takes_too_long(tools, rfq_draft, monkeypatch):
    slow, *others = VENDORS
    monkeypatch.setattr(rfq_mail, "TIMEOUT", 1)
    run = rfq_draft(model=partial(PartlySilentModel, silent=(VENDORS[slow],)))
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
        wait_until(tools.finishes)
    assert saved_vendors(tools) == sorted(others)
    assert tools.finishes() == [{"status": "STOPPED", "reason": "TIME_LIMIT"}]


def test_rfq_draft_does_not_count_the_wait_for_a_model_slot(tools, rfq_draft, monkeypatch):
    # Three silent vendors take every slot, so the last one starts after their time is up.
    last, silent = str(uuid4()), tuple(VENDORS.values())
    data = tools.reads[f"/rfq-vendors/{next(iter(VENDORS))}/rfq"][1]
    vendor = data["vendors"][0] | {"rfqVendorId": last, "vendorName": "가상밸브"}
    tools.reads[f"/rfq-vendors/{last}/rfq"] = 200, data | {"vendors": [vendor]}
    monkeypatch.setitem(VENDORS, last, "가상밸브")
    monkeypatch.setattr(rfq_mail, "TIMEOUT", 0.5)
    run = rfq_draft(model=partial(PartlySilentModel, silent=silent))
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
        wait_until(tools.finishes)
    assert saved_vendors(tools) == [last]
    assert tools.finishes() == [{"status": "STOPPED", "reason": "TIME_LIMIT"}]


def test_rfq_draft_names_the_vendors_when_only_some_were_stopped(tools, rfq_draft, monkeypatch):
    missing, slow, good = VENDORS
    tools.reads[f"/rfq-vendors/{missing}/rfq"] = 404, None
    monkeypatch.setattr(rfq_mail, "TIMEOUT", 0.5)
    run = rfq_draft(model=partial(PartlySilentModel, silent=(VENDORS[slow],)))
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
        wait_until(tools.finishes)
    assert saved_vendors(tools) == [good]
    reason = f"{missing} HTTP_404, {slow} TIME_LIMIT"
    assert tools.finishes() == [{"status": "FAILED", "reason": reason}]


@pytest.mark.parametrize(
    ("task", "stage", "kind", "line"),
    [
        ("REMINDER_DRAFT", "REPLY", "REMINDER_MAIL", "- 회신 기한: 2099-01-08 18:00 (한국 시간)"),
        ("NOTICE_DRAFT", "RFQ", "NOTICE_MAIL", "- 사유: 요청 취소"),
    ],
)
def test_followup_reads_the_rfq_and_saves_one_draft(tools, monkeypatch, task, stage, kind, line):
    model = FixedChatModel(reply=lambda _: AIMessage(content=json.dumps(MAIL)))
    writer = "reminder_writer" if task == "REMINDER_DRAFT" else "notice_writer"
    harness = getattr(followup_mail, writer)(model)
    monkeypatch.setattr(runs, writer, lambda: harness)
    vendor = RFQ["vendors"][0] | {"replyDeadline": "2099-01-08T09:00:00Z"}
    tools.rfq = RFQ | {"vendors": [vendor]}
    tools.compare = 200, {"data": {"draftId": ID}}
    run = body(task=task, input=INPUTS[task])
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    assert [path for path, _, _ in tools.calls] == [
        f"/rfq-vendors/{ID}/rfq",
        "/mail-drafts",
        f"/runs/{run['taskRunId']}/finish",
    ]
    for _, headers, _ in tools.calls:
        assert (headers["X-Agent-Id"], headers["X-Stage"]) == ("quotation", stage)
    assert tools.calls[1][2]["kind"] == kind and line in tools.calls[1][2]["body"]
    assert tools.finishes() == [{"status": "DONE", "reason": None}]


def test_nego_target_proposes_for_every_vendor_then_reports_done(tools, monkeypatch):
    run = body(task="NEGO_TARGET", input={"rfqVendorIds": list(VENDORS), "quoteComparisonId": ID})
    model = FixedChatModel(reply=lambda _: AIMessage(content='{"targetAmount": 87000}'))
    monkeypatch.setattr(runs, "target_writer", lambda: negotiation_target.writer(model))
    table = f"/purchase-request-lines/{run['purchaseRequestLineId']}/comparisons"
    tools.reads[table] = 200, {"quoteComparisonId": ID, "basisQty": "1.000", "rows": []}
    # The mock answers T-29 and T-18 alike.
    target_range = {"minAmount": "85000.00", "maxAmount": "90000.00"}
    tools.compare = 200, {"data": {"targetRange": target_range, "basis": []}}
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    paths = [path for path, _, _ in tools.calls]
    assert paths[0] == table and paths[-1].endswith("/finish")
    for vendor_id in VENDORS:
        estimate, save = (
            paths.index(f"/rfq-vendors/{vendor_id}/negotiation-target{tail}")
            for tail in ("-range", "s")
        )
        assert estimate < save
    assert len(paths) == 2 + 2 * len(VENDORS)
    for _, headers, _ in tools.calls:
        assert (headers["X-Agent-Id"], headers["X-Stage"]) == ("negotiation", "COMPARE")
    assert tools.finishes() == [{"status": "DONE", "reason": None}]


def test_final_review_reads_the_table_and_saves_the_reasons(tools, monkeypatch):
    run = body(task="FINAL_REVIEW", input=INPUTS["FINAL_REVIEW"])
    model = FixedChatModel(reply=lambda _: AIMessage(content='{"text": "비교할 업체가 없습니다."}'))
    monkeypatch.setattr(runs, "review_writer", lambda: final_review.writer(model))
    line = f"/purchase-request-lines/{run['purchaseRequestLineId']}"
    row = {
        "rfqVendorId": ID,
        "quoteId": ID,
        "itemMatch": {"matched": True},
        "inclusion": "INCLUDED",
        "finalAmount": "87000.00",
        "expectedArrivalDate": "2027-01-20",
    }
    tools.reads[f"{line}/comparisons"] = 200, {"quoteComparisonId": ID, "rows": [row]}
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    assert [path for path, _, _ in tools.calls] == [
        f"{line}/comparisons",
        f"{line}/final-reviews",
        f"/runs/{run['taskRunId']}/finish",
    ]
    for _, headers, _ in tools.calls:
        assert (headers["X-Agent-Id"], headers["X-Stage"]) == ("handoff", "ERP_TRANSFER")
    assert tools.finishes() == [{"status": "DONE", "reason": None}]


def test_negotiation_draft_reads_the_target_and_saves_one_draft(tools, monkeypatch):
    model = FixedChatModel(reply=lambda _: AIMessage(content=json.dumps(MAIL)))
    monkeypatch.setattr(runs, "negotiation_writer", lambda: negotiation_mail.writer(model))
    run = body(task="NEGOTIATION_DRAFT", input=INPUTS["NEGOTIATION_DRAFT"])
    table = f"/purchase-request-lines/{run['purchaseRequestLineId']}/comparisons"
    target = {
        "draftVersionId": ID,
        "approvedAt": "2027-01-01T01:00:00Z",
        "targetAmount": "87000.00",
        "targetLeadDays": 14,
    }
    draft = {"kind": "NEGOTIATION_MAIL", "rfqVendorId": ID, "basisDraftVersionId": ID}
    tools.reads = {
        f"/mail-drafts/{ID}": (200, draft),
        f"/rfq-vendors/{ID}/negotiation-targets": (200, {"versions": [target]}),
        f"/rfq-vendors/{ID}/rfq": (200, RFQ),
        table: (200, {"quoteComparisonId": ID, "basisQty": "5.000", "rows": []}),
    }
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    saved, finish = "/mail-drafts", f"/runs/{run['taskRunId']}/finish"
    assert [path for path, _, _ in tools.calls] == [*tools.reads, saved, finish]
    for _, headers, _ in tools.calls:
        assert (headers["X-Agent-Id"], headers["X-Stage"]) == ("negotiation", "COMPARE")
    assert tools.finishes() == [{"status": "DONE", "reason": None}]


@pytest.fixture
def legal_run(tools, monkeypatch):
    """A LEGAL_REVIEW run for a mail that asks for a lower price. reply is the grade."""
    text = "사유 없이 대금을 깎지 않는다."
    clause = {"legalChunkId": "c-1", "docTitle": "가상 거래법", "docVersion": "1", "excerpt": text}
    # The mock answers T-19 and T-20 alike.
    tools.compare = 200, {"data": {"clauses": [clause], "requiresRiskAck": False}}
    grade = {
        "reviewRating": "CAUTION",
        "reasonText": "인하 사유가 필요합니다.",
        "revisionSuggestion": "사유를 적습니다.",
        "missingInfo": [],
        "refs": [{"legalChunkId": "c-1", "excerpt": text}],
    }

    def start(reply=grade, model=FixedChatModel, **draft):
        questions = FixedChatModel(reply=lambda _: AIMessage(content='{"questions": ["쟁점"]}'))
        grades = model(reply=lambda _: AIMessage(content=json.dumps(reply)))
        monkeypatch.setattr(runs, "legal_questioner", lambda: legal_review.questioner(questions))
        monkeypatch.setattr(runs, "legal_reviewer", lambda: legal_review.reviewer(grades))
        run = body(task="LEGAL_REVIEW", input=INPUTS["LEGAL_REVIEW"])
        mail = {
            "kind": "NEGOTIATION_MAIL",
            "rfqVendorId": ID,
            "basisDraftVersionId": ID,
            "versionNo": 1,
            "payloadHash": "sample",
            "priceCutRequested": True,
            "subject": "단가 협의",
            "body": "단가를 낮춰 주시기 바랍니다.",
        }
        table = f"/purchase-request-lines/{run['purchaseRequestLineId']}/comparisons"
        tools.reads = {
            f"/mail-drafts/{ID}": (200, mail | draft),
            f"/rfq-vendors/{ID}/negotiation-targets": (200, {"versions": []}),
            table: (200, {"quoteComparisonId": ID, "basisQty": "1.000", "rows": []}),
        }
        return run

    return start


def test_legal_review_reads_the_mail_and_amounts_then_saves_one_review(tools, legal_run):
    run = legal_run()
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    saved, finish = f"/mail-drafts/{ID}/legal-reviews", f"/runs/{run['taskRunId']}/finish"
    assert [path for path, _, _ in tools.calls] == [*tools.reads, "/legal/search", saved, finish]
    for _, headers, _ in tools.calls:
        assert (headers["X-Agent-Id"], headers["X-Stage"]) == ("negotiation", "COMPARE")
    assert tools.calls[-2][2]["reviewRating"] == "CAUTION"
    assert tools.finishes() == [{"status": "DONE", "reason": None}]


class SilentModel(FixedChatModel):
    async def _agenerate(self, *args, **kwargs):
        await asyncio.Event().wait()


@pytest.mark.parametrize(
    ("setup", "status", "reason"),
    [
        ({"versionNo": 2}, "FAILED", "VERSION_MISMATCH"),
        ({"reply": {"reviewRating": "SAFE"}}, "STOPPED", "VALIDATION_FAILED"),
        ({"model": SilentModel}, "STOPPED", "TIME_LIMIT"),
    ],
)
def test_legal_review_reports_why_there_is_no_review(
    tools, legal_run, monkeypatch, setup, status, reason
):
    if reason == "TIME_LIMIT":  # The others must not depend on how fast this computer is.
        monkeypatch.setattr(legal_review, "TIMEOUT", 1)
    run = legal_run(**setup)
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    assert tools.finishes() == [{"status": status, "reason": reason}]
    assert not [path for path, _, _ in tools.calls if path.endswith("/legal-reviews")]


SPEC = {"specName": "호칭경", "value": "50", "unit": "A"}
# Synthetic T-28 answer.
EVALUATION = {
    "runs": [
        {
            "evalRunId": ID,
            "criteria": [
                {
                    "criterionKey": "SPEC_1",
                    "isRequired": True,
                    "metaCode": "product_spec",
                    "value": SPEC,
                },
                {"criterionKey": "CAPABILITY", "isRequired": False, "value": None},
            ],
        }
    ]
}


RECOMMENDATION_STEPS = runs.recommendation_steps


def recommend_reply(messages):
    asked = json.loads(messages[1].text)
    if "listings" not in asked:
        return AIMessage(content=json.dumps({"terms": ["ball valve"]}))
    verdicts = [{"number": x["number"], "answer": "SAME"} for x in asked["listings"]]
    return AIMessage(content=json.dumps({"verdicts": verdicts}))


@pytest.fixture
def recommend(tools, monkeypatch):
    async def embed(texts):
        return [[float(n)] * 1024 for n in range(len(texts))]

    steps = Steps.build(FixedChatModel(reply=recommend_reply), embed)
    monkeypatch.setattr(runs, "recommendation_steps", lambda _: steps)
    monkeypatch.setenv("TERM_EMBEDDING_MODEL_ID", "test-embedding")
    tools.rfq = EVALUATION
    return body(task="VENDOR_RECOMMEND", input=INPUTS["VENDOR_RECOMMEND"])


LISTED = {
    "vendorId": 1,
    "businessRegNo": None,
    "bizStatus": None,
    "bizStatusAsOf": None,
    "matchedItems": [{"itemId": 1014, "rawName": "볼 밸브 50A"}],
}


@pytest.mark.parametrize(
    ("candidates", "saved"),
    [([], []), ([LISTED | {"matchedItems": []}], []), ([LISTED], ["/vendors/1"])],
)
def test_recommendation_reads_criteria_then_candidates_and_saves(
    tools, recommend, candidates, saved
):
    tools.compare = 200, {"data": {"candidates": candidates}}
    with TestClient(app) as client:
        assert post(client, recommend).status_code == 202
        wait_until(tools.finishes)
        assert post(client, recommend).status_code == 202
    line = recommend["purchaseRequestLineId"]
    search = {
        "purchaseRequestLineId": line,
        "specs": {"category": ["볼밸브"], "specList": [SPEC]},
        "terms": [
            {"text": "볼밸브", "embedding": [0.0] * 1024},
            {"text": "ball valve", "embedding": [1.0] * 1024},
        ],
        "embeddingModelId": "test-embedding",
    }
    calls = [(path, sent) for path, _, sent in tools.calls]
    assert calls[:2] == [
        (f"/purchase-request-lines/{line}/recommendation?evalRunId={ID}", None),
        ("/vendors/candidates", search),
    ]
    assert [path for path, _ in calls[2:-1]] == [f"/eval-runs/{ID}{path}" for path in saved]
    report = {"status": "DONE", "reason": None}
    assert calls[-1] == (f"/runs/{recommend['taskRunId']}/finish", report)
    for _, headers, _ in tools.calls:
        assert (headers["X-Agent-Id"], headers["X-Stage"]) == ("recommendation", "RECOMMEND")


@pytest.mark.parametrize(
    ("change", "calls", "reason"),
    [
        ({"read_status": 500}, 1, "HTTP_500"),
        ({"rfq": {"runs": []}}, 1, "EVALUATION_MISMATCH"),
        (
            {"rfq": {"runs": [{"evalRunId": str(uuid4()), "criteria": []}]}},
            1,
            "EVALUATION_MISMATCH",
        ),
        ({"rfq": {}}, 1, "ValidationError"),
        ({"compare": (503, {"error": {"code": "SEARCH_UNAVAILABLE"}})}, 2, "SEARCH_UNAVAILABLE"),
        ({"compare": (200, {"data": {}})}, 2, "ValidationError"),
    ],
)
def test_failed_lookup_is_never_reported_as_no_candidates(tools, recommend, change, calls, reason):
    for name, value in change.items():
        setattr(tools, name, value)
    with TestClient(app) as client:
        assert post(client, recommend).status_code == 202
    assert tools.finishes() == [{"status": "FAILED", "reason": reason}]
    assert len(tools.calls) == calls + 1


class BrokenModel(FixedChatModel):
    """Fails at one step of the item search: raises, or never answers."""

    step: str
    silent: bool = False

    async def _agenerate(self, messages, *args, **kwargs):
        if ("listings" in json.loads(messages[1].text)) == (self.step == "pick"):
            if self.silent:
                await asyncio.Event().wait()
            raise RuntimeError("볼 밸브 50A")
        return await super()._agenerate(messages, *args, **kwargs)


async def zeros(texts):
    return [[0.0] * 1024 for _ in texts]


async def broken_embed(texts):
    raise RuntimeError(texts[0])


async def silent_embed(texts):
    await asyncio.Event().wait()


def no_terms(messages):
    listings = json.loads(messages[1].text).get("listings", [])
    verdicts = [{"number": x["number"], "answer": "DIFFERENT"} for x in listings]
    answer = {"verdicts": verdicts} if listings else {"terms": []}
    return AIMessage(content=json.dumps(answer))


@pytest.mark.parametrize(
    ("model", "embed", "reason"),
    [
        (partial(BrokenModel, step="terms"), zeros, "MODEL_ERROR"),
        (partial(BrokenModel, step="pick"), zeros, "MODEL_ERROR"),
        (partial(BrokenModel, step="terms", silent=True), zeros, "TIME_LIMIT"),
        (partial(BrokenModel, step="pick", silent=True), zeros, "TIME_LIMIT"),
        (FixedChatModel, broken_embed, "RuntimeError"),
        (FixedChatModel, silent_embed, "TIME_LIMIT"),
    ],
)
def test_a_failed_search_is_never_reported_as_no_candidates(
    tools, recommend, monkeypatch, model, embed, reason
):
    steps = Steps.build(model(reply=no_terms), embed)
    monkeypatch.setattr(runs, "recommendation_steps", lambda _: steps)
    monkeypatch.setattr(item_search, "TIMEOUT", 0.5)
    tools.compare = 200, {"data": {"candidates": [LISTED]}}
    with TestClient(app) as client:
        assert post(client, recommend).status_code == 202
        wait_until(tools.finishes)
    assert tools.finishes() == [{"status": "FAILED", "reason": reason}]


@pytest.fixture
def configured(tools, recommend, monkeypatch):
    """The real embeddings for the environment, with a fixed model. Returns how it is reported."""
    build = RECOMMENDATION_STEPS
    build.cache_clear()
    monkeypatch.setattr(runs, "recommendation_steps", build)
    fixed = FixedChatModel(reply=recommend_reply)
    monkeypatch.setattr(runs, "chat_model", lambda **_: fixed)
    monkeypatch.setenv("TERM_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")
    tools.compare = 200, {"data": {"candidates": [LISTED]}}

    def run():
        with TestClient(app) as client:
            assert post(client, recommend).status_code == 202
            wait_until(tools.finishes)
        return tools.finishes()

    yield run
    build.cache_clear()


def test_laptop_recommends_without_aws(tools, configured, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setitem(sys.modules, "boto3", None)  # Importing it fails.
    assert configured() == [{"status": "DONE", "reason": None}]
    search = next(sent for path, _, sent in tools.calls if path == "/vendors/candidates")
    assert search["embeddingModelId"] == "amazon.titan-embed-text-v2:0"
    assert [len(term["embedding"]) for term in search["terms"]] == [1024, 1024]
    assert tools.calls[-2][0] == f"/eval-runs/{ID}/vendors/1"


@pytest.mark.parametrize(
    ("name", "value", "reason"),
    [
        ("TERM_EMBEDDING_MODEL_ID", "", "EMBEDDING_MODEL_MISSING"),
        ("TERM_EMBEDDING_MODEL_ID", " ", "EMBEDDING_MODEL_MISSING"),
        ("LLM_PROVIDER", "", "LocalModelConfigError"),
        ("LLM_PROVIDER", "openai", "LocalModelConfigError"),
    ],
)
@pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
def test_recommendation_with_a_bad_setting_fails_before_any_lookup(
    tools, configured, monkeypatch, provider, name, value, reason
):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(name, value)
    assert configured() == [{"status": "FAILED", "reason": reason}]
    assert len(tools.calls) == 1


@pytest.mark.parametrize(
    ("status", "report"),
    [
        (200, {"status": "DONE", "reason": None}),
        (403, {"status": "FAILED", "reason": "AccessDeniedException"}),
    ],
)
def test_aws_recommends_with_titan_or_fails(tools, configured, monkeypatch, caplog, status, report):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-only")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-only")
    client = bedrock_client()
    titan = Titan(client, [status])
    monkeypatch.setattr(embedding, "bedrock_client", lambda: client)
    assert configured() == [report]
    words, sent = {"볼밸브", "ball valve"}, {json.loads(r.body)["inputText"] for r in titan.sent}
    # One refusal stops the rest, so the other word may not be sent.
    assert sent == words if status == 200 else sent and sent <= words
    assert any("/vendors/" in path for path, _, _ in tools.calls) == (status == 200)
    assert "볼밸브" not in caplog.text


def test_recommendation_without_an_item_name_is_422(tools, recommend):
    recommend["input"] = {"evalRunId": ID}
    with TestClient(app) as client:
        assert code(post(client, recommend)) == (422, "VALIDATION_FAILED")
    assert not tools.calls


@pytest.mark.parametrize(
    "change",
    [
        {"task": "UNKNOWN"},
        {"taskRunId": "../x"},
        {"purchaseRequestId": None},
        {"purchaseRequestLineId": None},
        {"x": 1},
    ],
)
def test_invalid_request_is_422(tools, change):
    with TestClient(app) as client:
        assert code(post(client, body(**change))) == (422, "VALIDATION_FAILED")
    assert not tools.calls


def test_missing_token_is_401_before_anything_runs(tools):
    app.dependency_overrides.pop(verify_caller)
    with TestClient(app) as client:
        assert code(post(client, body())) == (401, "AUTH_REQUIRED")
    assert not tools.calls


@pytest.mark.parametrize("name", ["TOOL_API_URL", "TOOL_API_TOKEN_FILE"])
@pytest.mark.parametrize("value", [None, "/missing"])
def test_unusable_tool_settings_are_503_so_the_backend_retries(tools, monkeypatch, name, value):
    monkeypatch.delenv(name) if value is None else monkeypatch.setenv(name, value)
    with TestClient(app) as client:
        assert code(post(client, body())) == (503, "POLICY_UNAVAILABLE")
    assert not tools.calls


def test_logs_and_response_keep_the_callers_trace_id(tools, monkeypatch, capsys):
    trace = "ab" * 16
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", root.handlers[:])
    setup_logging()
    tools.compare = (500, {})
    with TestClient(app, headers={"X-Trace-Id": trace}) as client:
        assert post(client, body()).headers["X-Trace-Id"] == trace
        wait_until(tools.finishes)
        monkeypatch.delenv("TOOL_API_URL")
        assert post(client, body()).json()["error"]["traceId"] == trace
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    ours = [x for x in lines if x["msg"].startswith(("작업 실패", "도구 API 설정"))]
    assert [x["trace_id"] for x in ours] == [trace] * 2


def test_shutdown_reports_unfinished_work_as_failed(tools, monkeypatch):
    monkeypatch.setattr(runs, "WORK_GRACE", 0.05)
    tools.open.clear()
    with TestClient(app) as client:
        assert post(client, body()).status_code == 202
        tools.wait_for(1)
    assert tools.finishes() == [{"status": "FAILED", "reason": "SERVER_SHUTDOWN"}]


def test_shutdown_does_not_cut_off_a_report_in_progress(tools, monkeypatch):
    monkeypatch.setattr(runs, "WORK_GRACE", 0.05)
    tools.finish, tools.finish_delay = [503, 200], 0.2
    with TestClient(app) as client:
        assert post(client, body()).status_code == 202
    assert tools.finishes() == [{"status": "DONE", "reason": None}] * 2


def test_shutdown_names_the_runs_it_could_not_report(tools, monkeypatch, caplog):
    monkeypatch.setattr(runs, "WORK_GRACE", 0.05)
    monkeypatch.setattr(runs, "REPORT_GRACE", 0.05)
    tools.finish_delay = 0.5
    run = body()
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    assert any(run["taskRunId"] in r.getMessage() for r in caplog.records)


def test_undelivered_report_is_logged_and_a_resend_starts_over(tools, caplog):
    tools.finish = [503, 503, 503, 200]
    run = body()
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
        tools.wait_for(4)
        wait_until(lambda: caplog.records)
        assert caplog.records[0].pr_id == run["purchaseRequestId"]
        assert post(client, run).status_code == 202
    assert len(tools.finishes()) == 4
    assert any(run["taskRunId"] in r.getMessage() for r in caplog.records if r.levelname == "ERROR")
