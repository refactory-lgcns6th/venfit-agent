"""Why each vendor ranks where it does, with a fixed model and mock T-17 and T-21."""

import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import RunContext
from venfit_agent.harness.state import ToolError
from venfit_agent.tools import final_review
from venfit_agent.tools.final_review import INSTRUCTIONS, prepare_review, writer
from venfit_agent.tools.rfq_mail import DraftFailed

from .fakes.chat import FixedChatModel

SCOPE = RunContext(
    task_run_id="r",
    trace_id="trace",
    agent_id="handoff",
    stage="ERP_TRANSFER",
    purchase_request_id="pr-1",
    purchase_request_line_id="line-10",
)
PATH = "/purchase-request-lines/line-10"
CHEAP, FAST = "금액이 가장 낮지만 도착은 늦습니다.", "가장 빨리 도착합니다."


def row(number, amount, arrival, on_time=True, **changes):
    return {
        "rfqVendorId": f"rv-{number}",
        "vendorName": f"가상{number}상사",
        "quoteId": f"q-{number}",
        "itemMatch": {"matched": True},
        "inclusion": "INCLUDED",
        "finalAmount": amount,
        "expectedArrivalDate": arrival,
        "meetsRequestedDate": on_time,
    } | changes


ROWS = [
    row(1, "1200000.00", "2027-01-25", on_time=False),
    row(2, "1350000.50", "2027-01-18"),
]


def by_speed(asked):
    return FAST if asked["도착 예정일"] == "가장 빠름" else CHEAP


@pytest.fixture
def run(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("token")
    monkeypatch.setattr("venfit_agent.clients.backend.FINISH_RETRY_DELAYS", (0, 0))

    def run(rows=ROWS, reply=by_speed, save=None, comparison_id="cmp-1"):
        asked, saved = [], []

        def answer(messages):
            assert messages[0].text == INSTRUCTIONS
            asked.append(json.loads(messages[1].text))
            text = reply(asked[-1])
            if isinstance(text, Exception):
                raise text
            return AIMessage(content=json.dumps({"text": text}))

        def backend(request):
            assert request.headers["X-Agent-Id"] == "handoff"
            assert request.headers["X-Stage"] == "ERP_TRANSFER"
            path = request.url.path.removeprefix("/tools/v1")
            if request.method == "GET":
                assert path == f"{PATH}/comparisons"
                table = {"quoteComparisonId": "cmp-1", "rows": rows}
                return httpx.Response(200, json={"data": table})
            assert path == f"{PATH}/final-reviews"
            saved.append(json.loads(request.content))
            if save and (response := save(len(saved))):
                return response
            return httpx.Response(200, json={"data": {"quoteComparisonId": "f", "versionNo": 1}})

        tools = ToolClient("http://backend:8081/tools/v1", token, httpx.MockTransport(backend))
        harness = writer(FixedChatModel(reply=answer))
        error = None
        try:
            asyncio.run(prepare_review(harness, tools, SCOPE, comparison_id))
        except (DraftFailed, ToolError) as exc:
            error = exc
        return error, asked, saved

    return run


def texts(saved):
    return {e["rfqVendorId"]: e["text"] for e in saved[-1]["explanations"]}


def test_code_writes_the_numbers_and_all_vendors_go_in_one_call(run):
    error, _, saved = run()
    assert error is None
    assert saved == [
        {
            "basisQuoteComparisonId": "cmp-1",
            "explanations": [
                {
                    "rfqVendorId": "rv-1",
                    "text": f"최종 금액 1,200,000원, 도착 예정일 2027-01-25. {CHEAP}",
                    "evidenceIds": ["q-1"],
                },
                {
                    "rfqVendorId": "rv-2",
                    "text": f"최종 금액 1,350,000.5원, 도착 예정일 2027-01-18. {FAST}",
                    "evidenceIds": ["q-2"],
                },
            ],
        }
    ]


def test_model_sees_only_how_the_vendor_compares(run):
    _, asked, _ = run()
    assert sorted(asked, key=lambda q: q["최종 금액"]) == [
        {"최종 금액": "가장 낮음", "도착 예정일": "가장 빠르지 않음", "희망 입고일": "지키지 못함"},
        {"최종 금액": "가장 낮지 않음", "도착 예정일": "가장 빠름", "희망 입고일": "지킴"},
    ]


def test_ties_and_a_single_vendor_are_not_called_the_best(run):
    _, asked, _ = run([row(1, "100", "2027-01-18"), row(2, "100.00", "2027-01-20")])
    assert {q["최종 금액"] for q in asked} == {"다른 업체와 함께 가장 낮음"}
    _, [only], _ = run([row(1, "100", "2027-01-18", on_time=None)])
    assert only == {
        "최종 금액": "비교할 다른 업체 없음",
        "도착 예정일": "비교할 다른 업체 없음",
        "희망 입고일": "확인되지 않음",
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"inclusion": "REFERENCE_ONLY"},
        {"inclusion": "HOLD", "expectedArrivalDate": None},
        {"itemMatch": {"matched": False}},
        {"itemMatch": None},
        {"finalAmount": None},
        {"expectedArrivalDate": None},
    ],
)
def test_vendor_the_backend_does_not_rank_is_left_out_of_the_comparison(run, changes):
    left_out = row(3, "1.00", "2027-01-01") | changes
    error, asked, saved = run([*ROWS, left_out])
    assert error is None and len(asked) == 2
    assert set(texts(saved)) == {"rv-1", "rv-2"}
    assert "가장 낮음" in {q["최종 금액"] for q in asked}


def test_no_ranked_vendor_still_prepares_the_review(run):
    error, asked, saved = run([row(1, None, None, inclusion="NO_REPLY", quoteId=None)])
    assert error is None and not asked
    assert saved == [{"basisQuoteComparisonId": "cmp-1", "explanations": []}]


@pytest.mark.parametrize(
    "bad",
    [
        "3일 빠릅니다.",
        "최종 1순위입니다.",
        "첫 순위입니다.",
        "첫 번째로 좋습니다.",
        "일등입니다.",
        "일위입니다.",
        " \n",
    ],
)
def test_number_or_rank_is_rewritten_once(run, bad):
    error, asked, saved = run(ROWS[1:], lambda q: FAST if "다시 쓰는 이유" in q else bad)
    assert error is None and len(asked) == 2
    assert texts(saved)["rv-2"].endswith(FAST)


def test_one_failed_vendor_does_not_stop_the_others(run):
    error, asked, saved = run(reply=lambda q: "1순위" if q["최종 금액"] == "가장 낮음" else FAST)
    assert str(error) == "rv-1 EXPLANATION_CHECK_FAILED" and error.status == "FAILED"
    assert len(asked) == 3 and set(texts(saved)) == {"rv-2"}


def test_nothing_is_saved_when_every_vendor_fails(run):
    error, _, saved = run(reply=lambda _: RuntimeError("secret"))
    assert not saved and "MODEL_ERROR" in str(error) and "secret" not in str(error)


def test_slow_model_stops_the_run(run, monkeypatch):
    monkeypatch.setattr(final_review, "TIMEOUT", 0)
    error, _, saved = run()
    assert (str(error), error.status) == ("TIME_LIMIT", "STOPPED") and not saved


def test_replaced_comparison_stops_before_the_model(run):
    error, asked, saved = run(comparison_id="cmp-0")
    assert str(error) == "REVIEW_VERSION_STALE" and not asked and not saved


def test_lost_answer_is_sent_again_but_a_refusal_is_not(run):
    error, asked, saved = run(save=lambda n: httpx.Response(503) if n == 1 else None)
    assert error is None and len(asked) == 2 and saved[0] == saved[1] and len(saved) == 2

    refusal = httpx.Response(422, json={"error": {"code": "REASON_REQUIRED"}})
    error, _, saved = run(save=lambda _: refusal)
    assert error.code == "REASON_REQUIRED" and len(saved) == 1


def test_line_breaks_are_flattened(run):
    _, _, saved = run(ROWS[1:], lambda _: " 빨리\n도착합니다. ")
    assert texts(saved)["rv-2"].endswith("2027-01-18. 빨리 도착합니다.")
