"""First RFQ mail per vendor, with a fixed model and a mock T-14."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import RunContext
from venfit_agent.tools.rfq_mail import INSTRUCTIONS, draft_mails, writer

from .fakes.chat import FixedChatModel

FIXTURE = Path(__file__).parent / "fixtures/rfq.json"
SCOPE = RunContext(
    tenant_id="t",
    actor_id="a",
    task_run_id="r",
    trace_id="trace",
    agent_id="quotation",
    stage="RFQ",
    purchase_request_id="pr-1",
    purchase_request_line_id="line-10",
)
GOOD = {
    "subject": "육각볼트 M10 견적 요청드립니다",
    "greeting": "안녕하세요. 아래 품목의 견적을 요청드립니다.",
    "closing": "검토 부탁드립니다. 감사합니다.",
}


def rfqs():
    """One T-35 response per vendor."""
    rfq = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return {v["rfqVendorId"]: rfq | {"vendors": [v]} for v in rfq["vendors"]}


@pytest.fixture
def run(tmp_path):
    token = tmp_path / "token"
    token.write_text("token")

    def run(data, reply=lambda asked: GOOD, save=None):
        asked, saved = [], []

        def answer(messages):
            assert messages[0].text == INSTRUCTIONS
            asked.append(json.loads(messages[1].text))
            text = reply(asked[-1])
            return AIMessage(content=text if isinstance(text, str) else json.dumps(text))

        def backend(request):
            assert (request.method, request.url.path) == ("POST", "/tools/v1/mail-drafts")
            assert request.headers["X-Stage"] == "RFQ"
            assert request.headers["X-Pr-Line-Id"] == "line-10"
            saved.append(json.loads(request.content))
            if save and (response := save(saved[-1])):
                return response
            draft = {"draftId": "draft-" + saved[-1]["rfqVendorId"], "versionNo": 1}
            return httpx.Response(200, json={"data": draft})

        tools = ToolClient("http://backend:8081/tools/v1", token, httpx.MockTransport(backend))
        model = FixedChatModel(reply=answer)
        return asyncio.run(draft_mails(writer(model), tools, SCOPE, data)), asked, saved

    return run


def test_each_vendor_gets_one_draft_with_the_values_of_the_rfq(run):
    drafts, asked, saved = run(rfqs())
    assert [(d.rfq_vendor_id, d.draft_id, d.reason) for d in drafts] == [
        ("rv-1", "draft-rv-1", None),
        ("rv-2", "draft-rv-2", None),
        ("rv-3", "draft-rv-3", None),
    ]
    mails = {mail["rfqVendorId"]: mail for mail in saved}
    assert len(saved) == len(mails) == 3
    assert mails["rv-1"] == {
        "kind": "RFQ_MAIL",
        "rfqVendorId": "rv-1",
        "subject": GOOD["subject"],
        "body": """\
안녕하세요. 아래 품목의 견적을 요청드립니다.

- 품목: 육각볼트 M10
- 품목코드: ITEM-777
- 규격: 길이 30 mm, 재질 스테인리스
- 수량: 1,200 EA
- 희망 입고일: 2027-01-20
- 납품 장소: 가상 1공장 자재창고
- 회신 기한: 2027-01-08 18:00 (한국 시간)

회신 기한까지 귀사 양식의 견적서를 PDF로 보내 주시기 바랍니다.

검토 부탁드립니다. 감사합니다.""",
        "attachments": [],
    }
    # A vendor added later has its own deadline, and UTC 15:00 is the next day in Korea.
    assert "회신 기한: 2027-01-11 00:00 (한국 시간)" in mails["rv-2"]["body"]
    # The model sees nothing else: no code, quantity, date, price, address or other vendor.
    assert sorted(asked, key=lambda q: q["업체 이름"]) == [
        {"품목명": "육각볼트 M10", "업체 이름": name}
        for name in ("가상볼트", "가상볼트산업", "예시정밀")
    ]


BAD = [
    {"greeting": "안녕하세요. 100개 견적을 요청드립니다."},
    {"closing": "１월 안에 회신 부탁드립니다."},
    {"greeting": "안녕하세요. 예시정밀에도 요청했습니다."},
    {"greeting": "가상볼트산업 담당자님, 안녕하세요."},
    {"closing": " "},
]


@pytest.mark.parametrize("bad", BAD)
def test_unverified_text_is_rewritten_once(run, bad):
    data = rfqs()

    def reply(asked):
        wrong = asked["업체 이름"] == "가상볼트" and "다시 쓰는 이유" not in asked
        return GOOD | bad if wrong else GOOD

    drafts, asked, saved = run(data, reply)
    assert all(d.draft_id for d in drafts)
    assert len(asked) == 4 and len(saved) == 3
    # The reason must not tell the model another vendor's name.
    assert not any("예시정밀" in str(q) for q in asked if q["업체 이름"] == "가상볼트")


@pytest.mark.parametrize("bad", BAD)
def test_text_that_stays_wrong_is_not_saved(run, bad):
    drafts, asked, saved = run(
        rfqs(), lambda asked: GOOD | bad if asked["업체 이름"] == "가상볼트" else GOOD
    )
    assert [d.reason for d in drafts] == ["MAIL_CHECK_FAILED", None, None]
    assert len(asked) == 4
    assert sorted(mail["rfqVendorId"] for mail in saved) == ["rv-2", "rv-3"]


def test_shortened_item_name_is_sent_back_with_what_to_fix(run):
    def reply(asked):
        return GOOD if "다시 쓰는 이유" in asked else GOOD | {"subject": "M10 육각볼트 견적 요청"}

    drafts, asked, _ = run({"rv-1": rfqs()["rv-1"]}, reply)
    assert drafts[0].draft_id and "글자 그대로" in asked[1]["다시 쓰는 이유"]


def test_own_name_and_item_name_may_contain_numbers_and_another_name(run):
    data = rfqs()
    data["rv-2"]["vendors"][0]["vendorName"] = "가상볼트 21"
    drafts, asked, _ = run(
        {k: data[k] for k in ("rv-1", "rv-2")},
        lambda asked: GOOD | {"greeting": f"{asked['업체 이름']} 담당자님, 육각볼트 M10 건입니다."},
    )
    assert all(d.draft_id for d in drafts) and len(asked) == 2


def test_name_of_a_vendor_without_a_mail_is_still_refused(run):
    data = rfqs()
    data["rv-3"]["vendors"][0]["replyDeadline"] = None
    bad = GOOD | {"greeting": "예시정밀에도 요청했습니다."}
    drafts, _, saved = run(data, lambda asked: bad)
    assert [d.reason for d in drafts[:2]] == ["MAIL_CHECK_FAILED"] * 2 and not saved


@pytest.mark.parametrize("item", ["육각볼트  M10", "육각볼트\u00a0M10", "육각볼트\nM10"])
def test_spacing_does_not_matter(run, item):
    data = {"rv-1": rfqs()["rv-1"]}
    data["rv-1"]["snapshot"]["itemName"] = item
    drafts, asked, saved = run(data, lambda asked: GOOD | {"subject": f"{item}\n견적 요청"})
    assert drafts[0].draft_id and len(asked) == 1
    assert saved[0]["subject"] == "육각볼트 M10 견적 요청"


@pytest.mark.parametrize(
    ("place", "field"),
    [
        *(
            ("snapshot", f)
            for f in ("itemName", "erpItemCode", "qty", "uom", "requestedDeliveryDate")
        ),
        ("vendors", "replyDeadline"),
        ("vendors", "vendorName"),
    ],
)
def test_missing_value_stops_that_vendor_before_the_model(run, place, field):
    data = rfqs()
    rfq = data["rv-1"] = json.loads(json.dumps(data["rv-1"]))
    (rfq["snapshot"] if place == "snapshot" else rfq["vendors"][0])[field] = None
    drafts, asked, saved = run(data)
    assert drafts[0].draft_id is None and field in drafts[0].reason
    assert [d.reason for d in drafts[1:]] == [None, None]
    assert len(asked) == len(saved) == 2


@pytest.mark.parametrize(
    "broken",
    [
        None,
        [],
        {"vendors": None},
        {"vendors": []},
        {"vendors": [None]},
        {"vendors": [{"rfqVendorId": "rv-1", "vendorName": " "}]},
        {"vendors": [{"rfqVendorId": "rv-1", "vendorName": 5}]},
    ],
)
def test_broken_response_does_not_stop_the_others(run, broken):
    drafts, _, saved = run(rfqs() | {"rv-1": broken})
    assert drafts[0].reason.startswith("VALIDATION_FAILED") and len(saved) == 2


def test_response_of_another_vendor_is_not_used(run):
    drafts, asked, saved = run({"rv-1": rfqs()["rv-2"]})
    assert drafts[0].reason == "VENDOR_MISMATCH" and not asked and not saved


def test_payment_terms_are_written_when_given(run):
    data = rfqs()["rv-1"]
    data["conditions"] = {"deliveryPlace": None, "paymentTerms": "월말 마감 익월 30일"}
    _, _, saved = run({"rv-1": data})
    assert "\n- 결제 조건: 월말 마감 익월 30일\n" in saved[0]["body"]
    assert "납품 장소" not in saved[0]["body"]


@pytest.mark.parametrize(
    ("specs", "line"),
    [
        (None, None),
        ({}, None),
        ([], None),
        ({"category": ["볼트"], "specList": []}, None),
        ([{"specName": "길이", "minValue": 1.5, "maxValue": 2, "unit": "m"}], "길이 1.5~2 m"),
        ([{"specName": "압력", "minValue": 10, "unit": "bar"}], "압력 10 bar 이상"),
        ([{"specName": "무게", "maxValue": 0, "unit": "kg"}], "무게 0 kg 이하"),
        ([{"specName": "두께", "value": 0.0000005, "unit": "m"}], "두께 0.0000005 m"),
        ([{"specName": "등급", "value": "010"}], "등급 010"),
    ],
)
def test_specs(run, specs, line):
    data = rfqs()["rv-1"]
    if isinstance(specs, list) and specs:
        specs = {"category": [], "specList": specs}
    data["snapshot"]["specs"] = specs
    _, _, saved = run({"rv-1": data})
    found = [row for row in saved[0]["body"].split("\n") if row.startswith("- 규격")]
    assert found == ([f"- 규격: {line}"] if line else [])


@pytest.mark.parametrize(
    "specs",
    [
        [{"name": "길이"}],
        {"specList": [{"specName": "길이"}]},
        {"specList": [{"specName": "방폭", "value": True}]},
        {"specList": [{"specName": "길이", "value": 10, "minValue": 5}]},
    ],
)
def test_spec_that_cannot_be_written_is_not_dropped(run, specs):
    data = rfqs()["rv-1"]
    data["snapshot"]["specs"] = specs
    drafts, asked, saved = run({"rv-1": data})
    assert "specs" in drafts[0].reason and not asked and not saved


def test_failed_save_leaves_the_other_drafts_and_is_not_sent_again(run):
    def save(mail):
        if mail["rfqVendorId"] == "rv-1":
            return httpx.Response(409, json={"error": {"code": "RFQ_ALREADY_SENT"}})
        if mail["rfqVendorId"] == "rv-2":
            raise httpx.ReadTimeout("no answer")

    drafts, asked, saved = run(rfqs(), save=save)
    assert [d.reason for d in drafts] == ["RFQ_ALREADY_SENT", "ReadTimeout", None]
    assert drafts[2].draft_id == "draft-rv-3"
    assert len(asked) == len(saved) == 3


def test_model_failure_is_reported_for_that_vendor(run):
    drafts, asked, saved = run(
        rfqs(), lambda asked: "문장" if asked["업체 이름"] == "예시정밀" else GOOD
    )
    assert [d.reason for d in drafts] == [None, None, "VALIDATION_FAILED"]
    assert len(asked) == 3 and len(saved) == 2
