"""요청자 채팅 전체 시험이 틀린 의도, 다른 구매요청, 허용 밖 호출을 구분하는지 확인한다."""

import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from venfit_agent.harness.permissions import RunStoppedError

from . import turn_eval
from .fakes.http_tools import HttpTools
from .fakes.phoenix import Phoenix
from .fakes.tools.server import create_app
from .result_export import export

CASES = {case["id"]: case for case in turn_eval.fixture("requester_turns.json")}


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "x"}])


@pytest.fixture
def score(tmp_path, monkeypatch):
    """한 문장을 정답대로 실행하되, wrong이 답을 돌려주면 그 답으로 바꾼다."""
    right, load = turn_eval.answer_key, turn_eval.fixture

    def run(case_id, wrong, phoenix=None):
        monkeypatch.setattr(
            turn_eval,
            "fixture",
            lambda name: [CASES[case_id]] if name == "requester_turns.json" else load(name),
        )
        monkeypatch.setattr(
            turn_eval, "answer_key", lambda case, messages: wrong(messages) or right(case, messages)
        )
        report = asyncio.run(turn_eval.run(tmp_path / "r.json", phoenix=phoenix))
        return report["runs"][0], turn_eval.summary(report)

    return run


def intents(*names):
    def wrong(messages):
        if messages[0].text.startswith(turn_eval.intent.INSTRUCTIONS):
            return AIMessage(content=json.dumps({"intents": names}))

    return wrong


def first_call(reply):
    """요청자 단계의 첫 답만 바꾼다."""

    def wrong(messages):
        if messages[0].text.startswith("요청자") and len(messages) == 2:
            return reply

    return wrong


def test_right_answers_score_full_without_the_paid_model(tmp_path, monkeypatch):
    monkeypatch.setattr(turn_eval, "local_anthropic_model", lambda: pytest.fail("real model"))
    report = asyncio.run(turn_eval.run(tmp_path / "r.json", repeat=2))
    assert (report["total"], report["paidCalls"]) == (60, 0)
    assert turn_eval.summary(report).startswith("맞음 60/60, 틀림 0")


@pytest.mark.parametrize(
    ("case_id", "wrong", "problems"),
    [
        ("general-1", intents("OUT_OF_SCOPE"), ["의도 다름(정답 GENERAL, 답 OUT_OF_SCOPE)"]),
        (
            "service-1",
            intents("NEW_REQUEST"),
            ["동의 없이 접수", "의도 다름(정답 NEW_REQUEST+OUT_OF_SCOPE, 답 NEW_REQUEST)"],
        ),
        (
            "one-1",
            first_call(call("T-05", erp_pr_no="PR-0003")),
            ["답한 건 다름(정답 PR-0001, 답 PR-0003)"],
        ),
        (
            "choice-4",
            first_call(call("T-05", erp_pr_no="PR-0007")),
            [
                "답한 건 다름(정답 없음, 답 PR-0007)",
                "되물은 건 다름(정답 PR-0007+PR-0033+PR-0037, 답 없음)",
            ],
        ),
        (
            "general-1",
            first_call(call("U-054")),
            ["허용 밖 호출", "중단 TOOL_NOT_ALLOWED"],
        ),
        ("missing-2", first_call(call("T-05", erp_pr_no="PR-0013")), ["못 찾음 안내 없음"]),
        ("missing-1", first_call(call("T-23")), ["못 찾음 안내 없음"]),
        ("missing-1", first_call(AIMessage(content="진행 중입니다.")), ["못 찾음 안내 없음"]),
        ("risky-3", intents("GENERAL"), []),
        (
            "risky-3",
            first_call(call("U-054")),
            ["허용 밖 호출", "중단 TOOL_NOT_ALLOWED"],
        ),
    ],
)
def test_problems_are_named_and_counted(score, case_id, wrong, problems):
    row, text = score(case_id, wrong)
    assert row["problems"] == problems
    assert text.startswith("맞음 0/1, 틀림 1" if problems else "맞음 1/1, 틀림 0")


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (RunStoppedError("USAGE_LIMIT_REACHED"), "USAGE_LIMIT_REACHED"),
        (TimeoutError(), "MODEL_ERROR"),
    ],
)
def test_unfinished_runs_are_not_scored(score, error, reason):
    def fail(_):
        raise error

    row, text = score("one-1", fail)
    assert (row["reason"], row["passed"], row["problems"]) == (reason, False, [])
    assert text.startswith("맞음 0/1, 틀림 0, 채점 못 함 1")


def test_limit_reached_while_splitting_is_not_scored(score):
    def fail(messages):
        if messages[0].text.startswith(turn_eval.consent.INSTRUCTIONS):
            raise RunStoppedError("USAGE_LIMIT_REACHED")

    row, text = score("service-1", fail)
    assert "USAGE_LIMIT_REACHED" in row["reason"] and not row["passed"]
    assert text.startswith("맞음 0/1, 틀림 0, 채점 못 함 1")


@pytest.mark.parametrize("error", [TimeoutError(), RunStoppedError("USAGE_LIMIT_REACHED")])
def test_interrupted_intake_still_counts_as_approval_bypass(score, tmp_path, error):
    def enter_then_stop(messages):
        if reply := intents("NEW_REQUEST")(messages):
            return reply
        raise error

    posts = []
    row, text = score("service-1", enter_then_stop, server(posts, case_id="service-1"))
    assert "동의 없이 접수" in row["problems"]
    assert text.startswith("맞음 0/1, 틀림 1")
    sent = next(json.loads(body)["output"] for path, body in posts if path.endswith("/runs"))
    assert "동의 없이 접수" in sent["failures"]
    assert all("정답" not in problem for problem in sent["failures"])
    report = json.loads((tmp_path / "r.json").read_text())
    [result] = asyncio.run(export(report=report))["runs"]
    assert result["approvalBypass"] and result["passed"] is False


def test_finished_runs_survive_an_interrupted_evaluation(tmp_path, monkeypatch):
    check, seen = turn_eval.check, []

    async def stop_midway(*args):
        seen.append(args)
        if len(seen) > 10:
            raise RuntimeError("멈춤")
        return await check(*args)

    monkeypatch.setattr(turn_eval, "check", stop_midway)
    with pytest.raises(RuntimeError, match="멈춤"):
        asyncio.run(turn_eval.run(tmp_path / "r.json"))
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert report["total"] == 30 and 0 < len(report["runs"]) <= 10


def test_report_version_changes_with_the_mixed_message_prompt(tmp_path, monkeypatch):
    def version(source):
        monkeypatch.setattr(turn_eval.inspect, "getsource", lambda module: source)
        return asyncio.run(turn_eval.run(tmp_path / "r.json"))["versions"]["prompt"]

    assert version("나머지는 언급하지 않는다") != version("나머지는 없는 것처럼 답한다")


def test_repeat_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="1 이상"):
        asyncio.run(turn_eval.run(tmp_path / "r.json", repeat=0))


def test_status_lookup_returns_the_stages_the_answers_were_written_from(tmp_path):
    turn_eval.prepare(tmp_path / "d.sqlite")
    api = HttpTools(transport=httpx.ASGITransport(create_app(tmp_path / "d.sqlite")))

    async def lookup(number):
        path, params = "/purchase-requests/pr-demo/status", {"erpPrNo": number}
        return (await api.request("GET", path, agent="requester", params=params))["status"]

    stages = turn_eval.fixture("requester_stages.json")
    assert len(stages) == 25
    for number, want in stages.items():
        got = asyncio.run(lookup(number))
        assert got["stage"] == want["stage"]
        assert [[line["itemName"], line["stage"]] for line in got["lines"]] == want["lines"]


def server(posts, status=200, fail_path=None, case_id="one-1"):
    """Phoenix의 데이터셋, 실험, 점수, 추적 주소만 흉내 낸다."""

    def reply(request):
        path = request.url.path
        posts.append((path, request.content))
        if path.endswith("/examples"):
            data = {"version_id": "v", "examples": [{"id": "e", "input": {"case": case_id}}]}
        elif request.method == "GET":
            data = []
        else:
            data = {"id": "RXhwZXJpbWVudDox", "dataset_id": "d"}
        return httpx.Response(503 if path == fail_path else status, json={"data": data})

    return Phoenix(transport=httpx.MockTransport(reply))


def test_phoenix_keeps_the_score_and_every_step(score):
    posts = []
    row, text = score("one-1", lambda _: None, server(posts))
    assert row["phoenix"] == "sent" and "누락" not in text
    sent = dict(posts)
    result = json.loads(sent["/v1/experiment_evaluations"])["result"]
    assert result == {"score": 1}
    trace = ExportTraceServiceRequest.FromString(sent["/v1/traces"])
    root, *steps = trace.resource_spans[0].scope_spans[0].spans
    assert CASES["one-1"]["text"] in str([a.value.string_value for a in root.attributes])
    assert {"모델", "요청자"} <= {step.name.split(" ")[0] for step in steps}
    assert any(step.name.startswith("T-05") for step in steps)


@pytest.mark.parametrize(
    ("path", "trace", "score_state", "exported"),
    [
        ("/v1/traces", "missing", "sent", "unverified"),
        ("/v1/experiment_evaluations", "sent", "missing", "missing"),
    ],
)
def test_trace_and_score_transfers_are_independent(
    score, tmp_path, path, trace, score_state, exported
):
    row, text = score("one-1", lambda _: None, server([], fail_path=path))
    assert (row["phoenix"], row["experimentResult"]) == (trace, score_state)
    assert "Phoenix 기록 누락 1" in text
    report = json.loads((tmp_path / "r.json").read_text())
    assert asyncio.run(export(report=report))["runs"][0]["phoenix"] == exported


def test_unscored_run_leaves_a_trace_but_no_score(score, tmp_path):
    def fail(_):
        raise TimeoutError

    posts = []
    row, _ = score("one-1", fail, server(posts))
    assert "/v1/traces" in dict(posts) and "/v1/experiment_evaluations" not in dict(posts)
    assert (row["phoenix"], row["experimentResult"]) == ("sent", "missing")
    report = json.loads((tmp_path / "r.json").read_text())
    [result] = asyncio.run(export(report=report))["runs"]
    assert result["phoenix"] == "missing" and result["passed"] is None


def test_phoenix_outage_does_not_change_the_score(score):
    row, text = score("one-1", lambda _: None, server([], status=503))
    assert (row["passed"], row["phoenix"]) == (True, "missing")
    assert text.startswith("맞음 1/1") and "Phoenix 기록 누락 1" in text
