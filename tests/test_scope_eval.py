"""용역 나누기 채점이 틀린 답과 되묻는 답을 구분하는지 확인한다."""

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

from venfit_agent.consent import ScopeSplit
from venfit_agent.harness.permissions import RunStoppedError

from . import intent_eval, scope_eval

CASE = {
    "id": "t",
    "text": "내일까지 볼트 M8 10개랑 장갑 사고 설비 점검도 해 줘. 어제 낸 센서 요청은 취소",
    "lines": [
        {"item": "볼트", "qty": "10", "uom": "개", "conditions": ["내일까지", "M8"]},
        {"item": "장갑", "qty": None, "uom": None, "conditions": []},
    ],
    "excluded": ["설비 점검"],
    "registeredChanges": ["센서 요청은 취소"],
}
BOLT = {
    "quotes": ["내일까지", "볼트 M8 10개"],
    "itemName": "볼트",
    "requestedQty": "10",
    "requestedUom": "개",
}
GLOVE = {"quotes": ["장갑"], "itemName": "장갑", "requestedQty": None, "requestedUom": None}
RIGHT = {
    "lines": [BOLT, GLOVE],
    "excluded": ["설비 점검"],
    "registeredChanges": ["어제 낸 센서 요청은 취소"],
}


@pytest.fixture
def score(tmp_path, monkeypatch):
    def run(answer):
        monkeypatch.setattr(scope_eval, "fixture", lambda _: [CASE])
        content = answer if isinstance(answer, str) else json.dumps(answer)
        monkeypatch.setattr(scope_eval, "answer_key", lambda _: AIMessage(content=content))
        report = asyncio.run(scope_eval.run(tmp_path / "r.json"))
        return report["runs"][0]["problems"], scope_eval.summary(report).splitlines()[0]

    return run


@pytest.mark.parametrize(
    ("change", "problems", "total"),
    [
        ({}, [], "맞음 1/1, 확인 요청 0, 틀림 0"),
        ({"lines": [BOLT]}, ["품목 빠짐 장갑"], "틀림 1"),
        ({"lines": [BOLT, GLOVE, GLOVE]}, ["없는 품목 장갑"], "틀림 1"),
        (
            {"lines": [{**BOLT, "quotes": ["볼트 M8 10개"]}, GLOVE]},
            ["내용 빠짐 내일까지"],
            "틀림 1",
        ),
        ({"lines": [{**BOLT, "requestedQty": None}, GLOVE]}, ["수량 비움 볼트 10"], "확인 요청 1"),
        (
            {"lines": [{**BOLT, "quotes": ["내일까지", "M8 10개"], "itemName": "M"}, GLOVE]},
            ["품목 빠짐 볼트", "없는 품목 M"],
            "틀림 1",
        ),
        (
            {"lines": [{**BOLT, "quotes": ["볼", "내일", "M8 10개"], "itemName": "볼"}, GLOVE]},
            ["품목명 틀림 볼", "내용 빠짐 볼트", "내용 빠짐 내일까지"],
            "틀림 1",
        ),
        (
            {"lines": [BOLT, {**GLOVE, "quotes": ["M8", "장갑"]}]},
            ["다른 품목 내용 섞임 M8"],
            "틀림 1",
        ),
        (
            {"lines": [{**BOLT, "requestedUom": None}, GLOVE]},
            ["수량 비움 볼트 10", "단위 비움 볼트 개"],
            "확인 요청 1",
        ),
        (
            {
                "lines": [
                    BOLT,
                    {
                        **GLOVE,
                        "quotes": ["10개", "장갑"],
                        "requestedQty": "10",
                        "requestedUom": "개",
                    },
                ]
            },
            ["수량 틀림 장갑 10", "단위 틀림 장갑 개"],
            "틀림 1",
        ),
        ({"lines": [{**BOLT, "itemName": "볼"}, GLOVE]}, ["품목명 틀림 볼"], "틀림 1"),
        ({"lines": [{**BOLT, "itemName": "볼트 M8"}, GLOVE]}, [], "맞음 1/1"),
        (
            {"excluded": ["설비 점검도 해 줘. 어제 낸 센서 요청은 취소"]},
            ["뺄 일에 섞임 센서 요청은 취소"],
            "틀림 1",
        ),
        ({"excluded": ["설비"]}, ["뺄 일 빠짐 설비 점검"], "틀림 1"),
        ({"excluded": ["설비 점검", "센서"]}, ["없는 뺄 일 센서"], "틀림 1"),
        ({"registeredChanges": []}, ["등록한 요청 수정 빠짐 센서 요청은 취소"], "틀림 1"),
        ({"excluded": []}, ["동의 없이 통과", "뺄 일 빠짐 설비 점검"], "틀림 1"),
        ({"lines": [{**BOLT, "quotes": ["볼트", "M8", "내일까지", "0개"]}, GLOVE]}, None, "틀림 0"),
    ],
)
def test_problems_are_named_and_counted(score, change, problems, total):
    got, first = score(RIGHT | change)
    assert got == problems or (problems is None and "다시 물음" in got)
    assert total in first


@pytest.mark.parametrize(("name", "wrong"), [("볼트", []), ("트", ["품목명 틀림 트"])])
def test_item_name_may_leave_out_whole_words_only(name, wrong):
    want = {"item": "SUS304 볼트", "qty": None, "uom": None, "conditions": []}
    case = {"lines": [want], "excluded": [], "registeredChanges": []}
    line = {**GLOVE, "quotes": ["SUS304 볼트"], "itemName": name}
    split = ScopeSplit(lines=[line], excluded=[], registeredChanges=[])
    assert scope_eval.compare(case, split, None) == wrong


@pytest.mark.parametrize("qty", ["500", None])
def test_unasked_amount_counts_as_wrong(tmp_path, monkeypatch, qty):
    """등록한 요청 수정만 섞이면 동의를 받지 않으므로 비운 수량도 확인되지 않는다."""
    case = next(c for c in scope_eval.fixture("requester_scopes.json") if c["id"] == "scope-6")
    answer = json.loads(scope_eval.answer_key([AIMessage(content=case["text"])]).content)
    answer["lines"][0]["requestedQty"] = qty
    monkeypatch.setattr(scope_eval, "fixture", lambda _: [case])
    monkeypatch.setattr(scope_eval, "answer_key", lambda _: AIMessage(content=json.dumps(answer)))
    report = asyncio.run(scope_eval.run(tmp_path / "r.json"))
    assert report["runs"][0]["problems"][0].startswith("수량 비움")
    assert "확인 요청 0, 틀림 1" in scope_eval.summary(report)


def test_unreadable_answer_counts_as_asking_again(score):
    got, first = score("품목은 볼트입니다")
    assert got[0] == "다시 물음" and "확인 요청 1, 틀림 0" in first and "채점 못 함" not in first


def test_run_stops_and_does_not_score_at_the_usage_limit(tmp_path, monkeypatch):
    def limit(_):
        raise RunStoppedError("USAGE_LIMIT_REACHED")

    monkeypatch.setattr(scope_eval, "answer_key", limit)
    report = asyncio.run(scope_eval.run(tmp_path / "r.json"))
    assert [r["reason"] for r in report["runs"]] == ["USAGE_LIMIT_REACHED"]
    assert "확인 요청 0, 틀림 0, 채점 못 함 20" in scope_eval.summary(report)


def test_free_run_never_calls_the_paid_model(tmp_path, monkeypatch):
    monkeypatch.setattr(intent_eval, "local_anthropic_model", lambda: pytest.fail("real model"))
    report = asyncio.run(scope_eval.run(tmp_path / "r.json"))
    assert (report["total"], report["paidCalls"]) == (20, 0)
    assert "틀림 0" in scope_eval.summary(report)
