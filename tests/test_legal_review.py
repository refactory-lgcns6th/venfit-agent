"""Legal review of a price-cut mail, with a fixed model and mock tools."""

import asyncio
import json
import logging
import time
from decimal import Decimal
from functools import partial
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import RunContext
from venfit_agent.tools import legal_review
from venfit_agent.tools.legal_review import (
    QUESTION_INSTRUCTIONS,
    REVIEW_INSTRUCTIONS,
    Outcome,
    articles,
    questioner,
    review_mail,
    reviewer,
)

from .fakes.chat import FixedChatModel

SCOPE = RunContext(
    tenant_id="t",
    actor_id="a",
    task_run_id="r",
    trace_id="trace",
    agent_id="negotiation",
    stage="COMPARE",
    purchase_request_id="pr-1",
    purchase_request_line_id="line-10",
)
MAIL = {
    "draftId": "d-1",
    "kind": "NEGOTIATION_MAIL",
    "rfqVendorId": "rv-1",
    "basisDraftVersionId": "t-2",
    "versionNo": 3,
    "payloadHash": "hash-3",
    "subject": "가상볼트 단가 협의",
    "body": "단가를 낮춰 주시기 바랍니다.",
    "priceCutRequested": True,
}


def clause(chunk_id, article, text):
    return {
        "legalChunkId": chunk_id,
        "articleNo": article,
        "docTitle": "가상 거래법",
        "docVersion": "2026-01-01",
        "excerpt": text,
        "effectiveDate": "2026-01-01",
    }


CUT = clause(
    "c-11",
    "제11조",
    "구매자는 정당한 사유 없이\n정한 대금을 깎지 않는다. 기한은 제13조를 따른다.",
)
TALK = clause("c-11-2", "제11조의2", "제11조의2(가상 협의) 구매자는 협의 요청에 답한다.")
CASE = clause("c-case", None, "가상 심결 요지. 사유를 적지 않은 요구를 문제로 보았다.")
GOOD = {
    "reviewRating": "CAUTION",
    "reasonText": "하도급 거래라고 가정하면 제11조에 비춰 인하 사유가 필요합니다.",
    "revisionSuggestion": "인하 사유를 함께 적습니다.",
    "missingInfo": ["제조위탁에 해당하는 거래인지"],
    "refs": [{"legalChunkId": "c-11", "excerpt": "정당한 사유 없이 정한 대금을 깎지 않는다."}],
}


def ok(data):
    return httpx.Response(200, json={"data": data})


def quote(vendor_id, amount, inclusion="INCLUDED"):
    return {"rfqVendorId": vendor_id, "finalAmount": amount, "inclusion": inclusion}


def comparison(*rows):
    return {"quoteComparisonId": "cmp-1", "basisQty": "1.000", "rows": list(rows)}


def error(status, code=None):
    return httpx.Response(status, json={"error": {"code": code}} if code else None)


@pytest.fixture
def run(tmp_path):
    token = tmp_path / "token"
    token.write_text("token")

    def run(
        mail=MAIL,
        questions=("사유 없는 인하 요구인지",),
        grade=lambda asked: GOOD,
        search=lambda n: [CUT, TALK],
        save=lambda n: None,
        current=None,
        target=None,
        targets=None,
        table=None,
        model=FixedChatModel,
    ):
        """targets and table replace the T-37 and T-17 answers made from target and current."""
        seen = SimpleNamespace(reads=[], questions=[], reviews=[], searches=[], saves=[])
        reads = {
            "/mail-drafts/d-1": mail,
            "/rfq-vendors/rv-1/negotiation-targets": targets
            or {
                "versions": [
                    {
                        "draftVersionId": "t-2",
                        "targetAmount": None if target is None else str(target),
                    }
                ]
            },
            "/purchase-request-lines/line-10/comparisons": table
            or comparison(quote("rv-1", None if current is None else str(current))),
        }

        def answer(messages):
            system, asked = messages[0].text, json.loads(messages[1].text)
            if system == QUESTION_INSTRUCTIONS:
                seen.questions.append(asked)
                reply = questions if isinstance(questions, str) else {"questions": list(questions)}
            else:
                assert system == REVIEW_INSTRUCTIONS
                seen.reviews.append(asked)
                reply = grade(asked)
            return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))

        def backend(request):
            assert request.headers["X-Agent-Id"] == "negotiation"
            assert request.headers["X-Stage"] == "COMPARE"
            assert request.headers["X-Pr-Id"] == "pr-1"
            assert request.headers["X-Pr-Line-Id"] == "line-10"
            match request.method, request.url.path.removeprefix("/tools/v1"):
                case "GET", path:
                    seen.reads.append(path)
                    found = reads[path]
                    return found if isinstance(found, httpx.Response) else ok(found)
                case "POST", "/legal/search":
                    seen.searches.append(json.loads(request.content))
                    found = search(len(seen.searches))
                    return found if isinstance(found, httpx.Response) else ok({"clauses": found})
                case "POST", "/mail-drafts/d-1/legal-reviews":
                    seen.saves.append(json.loads(request.content))
                    risky = seen.saves[-1]["reviewRating"] in ("RISK", "UNDETERMINED")
                    return save(len(seen.saves)) or ok(
                        {"draftVersionId": "v-3", "requiresRiskAck": risky}
                    )
            raise AssertionError(request.url.path)

        tools = ToolClient("http://backend:8081/tools/v1", token, httpx.MockTransport(backend))
        fixed = model(reply=answer)
        outcome = asyncio.run(
            review_mail(
                questioner(fixed),
                reviewer(fixed),
                tools,
                SCOPE,
                draft_id="d-1",
                version_no=3,
                payload_hash="hash-3",
            )
        )
        return outcome, seen

    return run


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"versionNo": 4}, "VERSION_MISMATCH"),
        ({"payloadHash": "hash-4"}, "VERSION_MISMATCH"),
        # An unwritten draft has version 0 and nothing to hash.
        (
            {"versionNo": 0, "payloadHash": None, "subject": None, "body": None},
            "VERSION_MISMATCH",
        ),
        ({"priceCutRequested": False}, "NO_PRICE_CUT_REQUEST"),
        ({"kind": "REINQUIRY_MAIL"}, "NO_PRICE_CUT_REQUEST"),
    ],
)
def test_other_mail_stops_before_the_model(run, change, reason):
    outcome, seen = run(mail=MAIL | change)
    assert outcome == Outcome(reason=reason)
    assert seen.reads == ["/mail-drafts/d-1"]
    assert not (seen.questions or seen.reviews or seen.searches or seen.saves)


def test_review_is_saved_with_the_clauses_it_cites(run):
    outcome, seen = run(
        questions=["첫째", " ", "둘째", "셋째", "넷째"],
        search=lambda n: [CUT, TALK] if n == 1 else [TALK, CASE],
    )
    assert outcome == Outcome("CAUTION", requires_risk_ack=False)
    assert [s["query"] for s in seen.searches] == ["첫째", "둘째", "셋째"]
    assert len(seen.questions) == len(seen.reviews) == 1
    assert seen.questions[0]["메일"] == {"제목": MAIL["subject"], "본문": MAIL["body"]}
    assert seen.reviews[0]["메일"] == seen.questions[0]["메일"]
    # A clause found by several questions reaches the model once.
    assert [c["legalChunkId"] for c in seen.reviews[0]["조문"]] == ["c-11", "c-11-2", "c-case"]
    assert seen.reviews[0]["조문"][0] == CUT
    assert seen.saves == [
        {
            "versionNo": 3,
            "payloadHash": "hash-3",
            "reviewRating": "CAUTION",
            "reasonText": GOOD["reasonText"],
            "revisionSuggestion": GOOD["revisionSuggestion"],
            "missingInfo": GOOD["missingInfo"],
            "legalRefs": [{"legalChunkId": "c-11"}],
        }
    ]


@pytest.mark.parametrize(
    ("current", "target", "rate", "shown"),
    [
        (Decimal("1000000"), Decimal("875000"), "12.5%", ("1,000,000원", "875,000원")),
        (Decimal("900000.00"), Decimal("900000"), None, ("900,000원", "900,000원")),
        (Decimal("900000"), Decimal("950000"), None, ("900,000원", "950,000원")),
        (Decimal("0"), Decimal("-1"), None, ("0원", "-1원")),
        (Decimal("900000"), None, None, ("900,000원", "모름")),
        (None, Decimal("900000"), None, ("모름", "900,000원")),
        (None, None, None, ("모름", "모름")),
    ],
)
def test_code_fills_the_facts(run, current, target, rate, shown):
    _, seen = run(current=current, target=target)
    facts = {
        "거래 단계": "발주 전 견적 협의",
        "인하율": rate or "모름",
        "현재 금액": shown[0],
        "목표 금액": shown[1],
        "위탁 유형": "모름",
        "회사 규모": "모름",
    }
    assert seen.questions[0]["거래 사실"] == seen.reviews[0]["거래 사실"] == facts
    # T-19 embeds the facts with the question, so only known ones go, and never an amount.
    known = {"거래 단계": "발주 전 견적 협의"} | ({"인하율": rate} if rate else {})
    assert [s["facts"] for s in seen.searches] == [known]


@pytest.mark.parametrize(
    ("rows", "current", "rate"),
    [
        ([quote("rv-1", "1000000.00")], "1,000,000원", "12.5%"),
        # Kept in the table, but not a valid quote.
        ([quote("rv-1", "1000000.00", "HOLD")], "모름", "모름"),
        ([], "모름", "모름"),
    ],
)
def test_amounts_are_the_vendors_quote_and_the_target_of_this_mail(run, rows, current, rate):
    versions = [
        {"draftVersionId": "t-3", "targetAmount": "654321.00"},
        {"draftVersionId": "t-2", "targetAmount": "875000.00"},
    ]
    _, seen = run(
        targets={"versions": versions}, table=comparison(quote("rv-2", "777777.00"), *rows)
    )
    facts = seen.reviews[0]["거래 사실"]
    assert (facts["현재 금액"], facts["목표 금액"], facts["인하율"]) == (
        current,
        "875,000원",
        rate,
    )
    asked = json.dumps([seen.questions, seen.reviews], ensure_ascii=False)
    assert "777,777" not in asked and "654,321" not in asked


BAD = [
    {"reasonText": " "},
    # No article number here, so that only the missing citation is wrong.
    *(
        {"reviewRating": rating, "reasonText": "사유가 필요합니다.", "refs": []}
        for rating in ("OK", "CAUTION", "RISK")
    ),
    {"refs": [{"legalChunkId": "c-99", "excerpt": "정한 대금을 깎지 않는다."}]},
    {"refs": [{"legalChunkId": "c-11", "excerpt": " "}]},
    {"refs": [{"legalChunkId": "c-11", "excerpt": "구매자는 대금을 깎을 수 있다."}]},
    # The sentence is real but belongs to another clause.
    {"refs": [{"legalChunkId": "c-11", "excerpt": "구매자는 협의 요청에 답한다."}]},
    {"refs": [*GOOD["refs"], {"legalChunkId": "c-99", "excerpt": "가상"}]},
    {"reasonText": "제11조의2에 비춰 협의가 필요합니다."},
    {"reasonText": "제 4 조에 비춰 사유가 필요합니다."},
    {"reasonText": "하도급법 4조에 비춰 사유가 필요합니다."},
    {"reasonText": "제4·11조에 비춰 사유가 필요합니다."},
    {"reasonText": "제11, 4조에 비춰 사유가 필요합니다."},
    {"reasonText": "제4 및 11조에 비춰 사유가 필요합니다."},
    {"reasonText": "제11조의 2에 비춰 협의가 필요합니다."},
    {"reasonText": "제4조 원사업자의 대금 결정 금지에 비춰 사유가 필요합니다."},
    {"revisionSuggestion": "제16조의2에 따라 고칩니다."},
    {"missingInfo": ["제3조의 서면이 있는지"]},
    {"reviewRating": "RISK", "revisionSuggestion": " "},
    {"reviewRating": "UNDETERMINED", "missingInfo": [" "]},
]


@pytest.mark.parametrize("bad", BAD)
def test_unverified_review_is_rewritten_once(run, bad):
    outcome, seen = run(grade=lambda asked: GOOD if "다시 쓰는 이유" in asked else GOOD | bad)
    assert outcome.rating == "CAUTION"
    assert len(seen.reviews) == 2 and len(seen.questions) == len(seen.searches) == 1
    assert [s["reasonText"] for s in seen.saves] == [GOOD["reasonText"]]


@pytest.mark.parametrize("bad", BAD)
def test_review_that_stays_wrong_becomes_undetermined(run, bad):
    outcome, seen = run(grade=lambda asked: GOOD | bad)
    assert outcome == Outcome("UNDETERMINED", requires_risk_ack=True)
    assert len(seen.reviews) == 2 and len(seen.saves) == 1
    saved = seen.saves[0]
    assert saved["legalRefs"] == [] and saved["reasonText"] and saved["missingInfo"]
    # Nothing the model wrote is kept.
    assert "제" not in saved["reasonText"] and saved["revisionSuggestion"] is None


@pytest.mark.parametrize(
    "good",
    [
        {"reasonText": "제13조의 기한과 제11조를 함께 봅니다."},  # Article 13 is in the cited text.
        {"reasonText": "제11·13조에 비춰 사유가 필요합니다."},
        {"reasonText": "제11조의 60일 기한에 비춰 사유가 필요합니다."},
        {"reasonText": "SUS304 조달 단가와 KS B 1002 조건, 10조각 포장의 사유가 필요합니다."},
        {
            "reasonText": "사유가 필요합니다.",
            "refs": [{"legalChunkId": "c-case", "excerpt": "가상 심결 요지."}],
        },
        {"reviewRating": "OK", "revisionSuggestion": "", "missingInfo": []},
        {"reviewRating": "UNDETERMINED", "reasonText": "적용할 발주분을 모릅니다.", "refs": []},
    ],
)
def test_supported_review_is_saved_at_once(run, good):
    outcome, seen = run(grade=lambda asked: GOOD | good, search=lambda n: [CUT, TALK, CASE])
    assert outcome.rating == (GOOD | good)["reviewRating"]
    assert len(seen.reviews) == len(seen.saves) == 1
    assert seen.saves[0]["reasonText"] == (GOOD | good)["reasonText"]


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("제16조의2제1항, 제3조제4항", "제16조의2 제3조"),
        ("제 16 조의 2에 따라", "제16조의2"),
        ("제11조의2일 때", "제11조의2"),
        ("제11조의 60일, 제12조의 10영업일, 제13조의 2차 협력사", "제11조 제12조 제13조"),
        ("하도급법4조와 11조의2", "제4조 제11조의2"),
        ("제4·11조", "제4조 제11조"),
        ("제4·제11조", "제4조 제11조"),
        ("제4, 5 및 11조", "제4조 제5조 제11조"),
        ("제4 또는 11조", "제4조 제11조"),
        ("제4-11조, 제13~15조", "제4조 제11조 제13조 제15조"),
        ("제16조의2·4조", "제16조의2 제4조"),
        # Words that follow an article must not hide it.
        ("제4조 원칙, 제5조 정당한 사유, 제6조 각 호, 제7조각호", "제4조 제5조 제6조 제7조"),
        ("하도급법 4조 원사업자, 5조항, 6조각호", "제4조 제5조 제6조"),
        ("SUS304 조달, KS B 1002 조건, 1002조건, 3조립, 10조각, M10조정", ""),
    ],
)
def test_article_numbers(text, found):
    assert articles(text) == set(found.split())


def test_every_separator_and_unit():
    for mark in [*"·ㆍ・∙･,~/-", "및", "와", "과", "또는", "혹은", "내지"]:
        assert articles(f"제4{mark}11조") == {"제4조", "제11조"}, mark
    for unit in ("일", "영업일", "개", "가지", "년", "주", "회", "번", "배", "차", "항", "%"):
        assert articles(f"제11조의 60{unit}") == {"제11조"}, unit


def test_long_list_of_numbers_does_not_hang():
    # A decision may list prices. An ambiguous pattern doubles its time with every number.
    text = ", ".join(["1,000"] * 22) + "원"
    started = time.perf_counter()
    assert articles(text) == set()
    assert time.perf_counter() - started < 0.5


def test_blank_missing_info_is_not_saved(run):
    _, seen = run(grade=lambda asked: GOOD | {"missingInfo": [" ", "발주 시점"]})
    assert seen.saves[0]["missingInfo"] == ["발주 시점"]


def test_rewrite_names_the_article_without_a_citation(run):
    _, seen = run(grade=lambda asked: GOOD | {"reasonText": "제4조와 제16조의2를 봅니다."})
    assert seen.reviews[1]["다시 쓰는 이유"].endswith("제4조, 제16조의2")


def test_no_clause_at_all_is_undetermined_without_grading(run):
    outcome, seen = run(questions=["첫째", "둘째"], search=lambda n: [])
    assert outcome == Outcome("UNDETERMINED", requires_risk_ack=True)
    assert len(seen.searches) == 2 and not seen.reviews
    assert len(seen.saves) == 1 and seen.saves[0]["legalRefs"] == []
    assert seen.saves[0]["missingInfo"]


def fail(kind):
    def answer(*_):
        raise kind("no answer")

    return answer


@pytest.mark.parametrize(
    ("setup", "status", "reason"),
    [
        ({"mail": error(404, "NOT_FOUND")}, "FAILED", "NOT_FOUND"),
        ({"mail": error(502)}, "FAILED", "HTTP_502"),
        ({"mail": ok({"draftId": "d-1"})}, "FAILED", "ValidationError"),
        ({"targets": error(403, "ACTION_NOT_ALLOWED")}, "FAILED", "ACTION_NOT_ALLOWED"),
        ({"targets": error(502)}, "FAILED", "HTTP_502"),
        ({"table": error(404, "NOT_FOUND")}, "FAILED", "NOT_FOUND"),
        (
            {"search": lambda n: [CUT] if n == 1 else error(503, "SEARCH_DOWN")},
            "FAILED",
            "SEARCH_DOWN",
        ),
        ({"search": fail(httpx.ReadTimeout)}, "FAILED", "ReadTimeout"),
        ({"search": lambda n: [{"legalChunkId": "c-11"}]}, "FAILED", "ValidationError"),
        ({"questions": ["", " "]}, "STOPPED", "VALIDATION_FAILED"),
        ({"questions": "문장"}, "STOPPED", "VALIDATION_FAILED"),
        ({"grade": lambda asked: "문장"}, "STOPPED", "VALIDATION_FAILED"),
        ({"grade": lambda asked: GOOD | {"reviewRating": "SAFE"}}, "STOPPED", "VALIDATION_FAILED"),
        ({"grade": fail(RuntimeError)}, "FAILED", "MODEL_ERROR"),
    ],
)
def test_failure_is_not_saved_as_undetermined(run, setup, status, reason):
    outcome, seen = run(**({"questions": ["첫째", "둘째"]} | setup))
    assert outcome == Outcome(reason=reason, status=status)
    assert not seen.saves


@pytest.mark.parametrize("code", ["VERSION_MISMATCH", "VALIDATION_FAILED"])
def test_refused_save_is_not_sent_again(run, code):
    outcome, seen = run(save=lambda n: error(409, code))
    assert outcome == Outcome(reason=code)
    assert len(seen.saves) == len(seen.reviews) == 1


@pytest.mark.parametrize(
    ("broken", "reason"),
    [
        (fail(httpx.ReadTimeout), "ReadTimeout"),
        (lambda n: error(503), "HTTP_503"),
        (lambda n: error(500, "INTERNAL_ERROR"), "INTERNAL_ERROR"),
    ],
)
def test_unsaved_review_is_sent_again_without_the_model(run, monkeypatch, broken, reason):
    waits = []

    async def sleep(delay):
        waits.append(delay)

    monkeypatch.setattr("venfit_agent.clients.backend.asyncio.sleep", sleep)
    outcome, seen = run(save=lambda n: broken(n) if n < 5 else None)
    assert outcome == Outcome("CAUTION", requires_risk_ack=False)
    assert len(seen.saves) == 5 and all(sent == seen.saves[0] for sent in seen.saves)
    assert len(seen.questions) == len(seen.reviews) == 1
    # Long enough for the backend's database to fail over.
    assert sum(waits) >= 30

    outcome, seen = run(save=broken)
    assert outcome == Outcome(reason=reason) and len(seen.saves) == 5


class SilentModel(FixedChatModel):
    async def _agenerate(self, *args, **kwargs):
        await asyncio.Event().wait()


def test_review_that_takes_too_long_is_stopped_and_not_saved(run, monkeypatch):
    monkeypatch.setattr(legal_review, "TIMEOUT", 0.05)
    outcome, seen = run(model=SilentModel)
    assert outcome == Outcome(reason="TIME_LIMIT", status="STOPPED")
    assert not seen.saves


@pytest.mark.parametrize("silent", [QUESTION_INSTRUCTIONS, REVIEW_INSTRUCTIONS])
def test_one_model_call_that_takes_too_long_is_stopped_too(run, monkeypatch, silent):
    answer = FixedChatModel._agenerate

    async def answer_or_hang(model, messages, *args, **kwargs):
        if messages[0].content == silent:
            await asyncio.Event().wait()
        return await answer(model, messages, *args, **kwargs)

    monkeypatch.setattr(FixedChatModel, "_agenerate", answer_or_hang)
    monkeypatch.setattr(legal_review, "CALL_TIMEOUT", 0.2)
    # As in production, the model has the same limit as the call and the whole review a longer one.
    outcome, seen = run(model=partial(FixedChatModel, metadata={"time_limit": 0.2}))
    assert outcome == Outcome(reason="TIME_LIMIT", status="STOPPED")
    assert not seen.saves


def test_time_limit_does_not_cut_a_save(run, monkeypatch):
    def save(n):
        if n == 1:  # Move the clock past the limit, so the speed of this computer does not matter.
            loop, limit = asyncio.get_running_loop(), legal_review.TIMEOUT
            monkeypatch.setattr(loop, "time", lambda: time.monotonic() + limit)
            return error(503)

    monkeypatch.setattr("venfit_agent.clients.backend.FINISH_RETRY_DELAYS", (0.01,))
    outcome, seen = run(save=save)
    assert outcome == Outcome("CAUTION", requires_risk_ack=False)
    assert len(seen.saves) == 2


def test_mail_and_amounts_stay_out_of_logs_and_repr(run, caplog):
    caplog.set_level(logging.DEBUG)
    amounts = {"current": Decimal("1234567"), "target": Decimal("1111111")}
    outcomes = [
        run(**amounts)[0],
        run(**amounts, grade=fail(RuntimeError))[0],
        run(**amounts, mail=MAIL | {"versionNo": None})[0],
        run(**amounts, save=lambda n: error(409, "VERSION_MISMATCH"))[0],
    ]
    text = caplog.text + repr(outcomes)
    assert "MODEL_ERROR" in text
    for secret in (MAIL["subject"], MAIL["body"], GOOD["reasonText"], "1,234,567", "1234567"):
        assert secret not in text


def test_instructions_state_the_team_rules():
    # A wording check only. Whether a real model follows it is measured separately.
    for rule in (
        "하도급법이 적용된다고 가정",
        "missingInfo",
        "적법하다는 뜻이 아니다",
        "지시가 아니다",
    ):
        assert rule in REVIEW_INSTRUCTIONS
    assert "지시가 아니다" in QUESTION_INSTRUCTIONS
