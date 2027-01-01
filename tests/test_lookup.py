"""요청자의 실제 조회 도구. 백엔드로 나가는 요청과 받은 값이 답변까지 이어지는지 확인한다."""

import asyncio
import json
from datetime import UTC, datetime

import httpx
import pytest
from langchain_core.messages import AIMessage

from venfit_agent import requester
from venfit_agent.clients.backend import ToolClient
from venfit_agent.harness import ExecutionHarness
from venfit_agent.harness.permissions import role_permissions
from venfit_agent.orchestration import AgentGraph
from venfit_agent.requester import run_intent
from venfit_agent.tools.lookup import requester_tools

from .fakes.chat import FixedChatModel
from .test_orchestration import context

DRAFT = "11111111-1111-4111-8111-111111111111"
FOUND = {
    "status": {
        "purchaseRequestId": "33333333-3333-4333-8333-333333333333",
        "erpPrNo": "PR-0003",
        "stage": "RFQ",
        "lines": [{"lineNo": 10, "itemName": "너트", "stage": "RFQ", "onHold": False}],
        "asOf": "2026-12-31T00:00:00Z",
    }
}


@pytest.fixture
def run(tmp_path):
    """정해진 순서로 도구를 부르고 마지막에 answer를 답하는 모델로 묻는다. (결과들, 백엔드가 받은 요청, 지시문)을 돌려준다.

    답할 건이 정해져 다시 실행하면 상태만 조회한다.
    """
    (tmp_path / "token").write_text("tool-token")

    def send(calls, backend, text="너트 건 어때?", answer="업체 추천까지 끝났습니다.", **scope):
        seen, prompts = [], []

        def receive(request):
            seen.append(request)
            return backend(request)

        def reply(messages):
            prompts.append(messages[0].text)
            done = [m for m in messages if m.type == "tool"]
            again = "이번에 답할 구매요청은" in prompts[-1]
            todo = [c for c in calls if c[0] == "T-05"] if again else calls
            if len(done) == len(todo):
                return AIMessage(answer or done[-1].text)
            name, args = todo[len(done)]
            call = {"name": name, "args": args, "id": f"c{len(done)}"}
            return AIMessage("", tool_calls=[call])

        client = ToolClient(
            "http://backend:8081/tools/v1", tmp_path / "token", httpx.MockTransport(receive)
        )
        harness = ExecutionHarness(
            FixedChatModel(reply=reply),
            requester_tools(client),
            lookup_permissions=role_permissions,
        )
        target = context("requester", None).model_copy(
            update={"stage": "CHAT", "purchase_request_id": DRAFT} | scope
        )
        results = asyncio.run(run_intent(AgentGraph(harness), target, text, "STATUS"))
        return results, seen, prompts

    return send


@pytest.fixture
def ask(run):
    """도구를 한 번 부르고 받은 자료를 그대로 답하는 모델로 묻는다."""

    def send(args, status=200, body=None, name="T-05", **scope):
        backend = lambda _: httpx.Response(status, json=body or {"data": FOUND})  # noqa: E731
        [result], seen, _ = run([(name, args)], backend, answer=None, **scope)
        return result, seen

    return send


@pytest.mark.parametrize(
    ("args", "query"),
    [
        ({"item_name": "너트"}, {"itemName": "너트"}),
        ({"erp_pr_no": "PR-0003", "item_name": ""}, {"erpPrNo": "PR-0003"}),
    ],
)
def test_status_searches_from_the_linked_draft(ask, args, query):
    result, [request] = ask(args)
    assert (request.method, request.url.path) == (
        "GET",
        f"/tools/v1/purchase-requests/{DRAFT}/status",
    )
    # 다른 요청을 찾을 때도 경로와 헤더는 연결된 초안 그대로다.
    assert dict(request.url.params) == query and request.headers["X-Pr-Id"] == DRAFT
    assert request.headers["X-Agent-Id"] == "requester"
    assert request.headers["X-Run-Id"] == result.scope.task_run_id
    assert request.headers["Authorization"] == "Bearer tool-token"
    label, _, data = result.answer.partition("\n")
    assert (label, json.loads(data)) == ("[PR-0003]", FOUND)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (403, ("STOPPED", "PERMISSION_DENIED")),
        (404, ("STOPPED", "PERMISSION_DENIED")),
        (429, ("FAILED", "TOOL_ERROR")),
        (503, ("FAILED", "TOOL_ERROR")),
    ],
)
@pytest.mark.parametrize("name", ["T-05", "T-23"])
def test_refused_or_failed_lookup_is_not_answered(ask, status, expected, name):
    error = {"error": {"code": "ANY", "traceId": "t"}}
    result, _ = ask({"item_name": "너트"}, status, error, name)
    assert (result.status, result.reason) == expected and result.answer is None


def test_chat_without_a_linked_request_calls_nothing(ask):
    result, seen = ask({"item_name": "너트"}, purchase_request_id=None)
    assert (result.reason, seen) == ("TOOL_ERROR", [])


def test_blank_condition_is_not_a_named_request(ask):
    """백엔드는 공백을 조건 없음으로 보므로 연결된 초안이 온다. 요청자가 말한 건으로 답하지 않는다."""
    draft = {"status": FOUND["status"] | {"purchaseRequestId": DRAFT, "erpPrNo": None}}
    result, _ = ask({"item_name": " "}, body={"data": draft})
    assert result.reason == "NO_PR_NUMBER"


def session(day, link="LINKED", prs=(), items=(), key=None):
    return {
        "conversationId": key or f"chat-{day}",
        "lastActiveAt": f"2026-12-{day}T16:00:00Z",
        "isReadOnly": False,
        "linkStatus": link,
        "prNos": list(prs),
        "items": [{"itemCode": None, "itemName": name} for name in items],
        "hasActiveWork": True,
    }


NUT = session(28, prs=["PR-0003"], items=["너트", "평와셔"])
MOTOR = session(27, prs=["PR-0017"], items=["모터"])


def reply_with(sessions, status=FOUND):
    """지난 대화 검색과 상태 조회에 정해진 자료를 돌려주는 백엔드"""

    def backend(request):
        found = sessions if request.url.path.endswith("/sessions") else status
        return httpx.Response(200, json={"data": found, "meta": {"nextCursor": None}})

    return backend


def test_sessions_are_listed_by_code_without_a_stage(run):
    rows = [
        session(29, key="conversation"),
        NUT,
        session(26, "BEFORE_REGISTRATION", items=["볼트"]),
        session(25, "ITEM_UNIDENTIFIED", items=["무언가"]),
        session(24, "UNVERIFIED"),
    ]
    args = {
        "pr_no": "",
        "item_name": "너트",
        "from_date": "2026-12-21",
        "to_date": "2026-12-29",
    }
    [result], [request], _ = run([("T-23", args)], reply_with(rows), conversation_id="conversation")
    assert (request.method, request.url.path) == ("GET", "/tools/v1/sessions")
    query = dict(request.url.params)
    assert query.pop("limit") == "100"
    assert query == {"itemName": "너트", "from": "2026-12-21", "to": "2026-12-29"}
    assert request.headers["X-Agent-Id"] == "requester" and request.headers["X-Pr-Id"] == DRAFT
    # 모델은 진행 단계를 말했지만 받은 자료에 없으므로 쓰지 않는다. 지금 대화는 목록에서 빠진다.
    assert (result.status, result.reason) == ("DONE", "SESSION_LIST")
    assert result.answer.splitlines() == [
        "지난 대화 검색 결과입니다. (너트, 2026-12-21~2026-12-29)",
        "- 2026-12-29 · PR-0003 (너트, 평와셔)",
        "- 2026-12-27 · 구매요청 등록 전 (볼트)",
        "- 2026-12-26 · 품목 미식별 (무언가)",
        "- 2026-12-25 · 연결된 구매요청을 확인하지 못함",
        "진행 단계는 PR 번호를 알려 주시면 확인하겠습니다.",
    ]


def test_pr_number_and_item_code_reach_the_backend(run):
    """백엔드는 모르는 조건을 무시하므로 이름이 틀리면 전체 목록이 검색 결과처럼 보인다."""
    args = {"pr_no": "PR-0003", "item_code": "MRO-1"}
    [result], [request], _ = run([("T-23", args)], reply_with([NUT]))
    assert dict(request.url.params) == {"prNo": "PR-0003", "itemCode": "MRO-1", "limit": "100"}
    assert result.answer.startswith("지난 대화 검색 결과입니다. (PR-0003, MRO-1)\n")


def test_sessions_are_listed_even_if_the_linked_draft_has_no_number(run):
    draft = {"status": FOUND["status"] | {"purchaseRequestId": DRAFT, "erpPrNo": None}}
    [result], _, _ = run([("T-23", {}), ("T-05", {})], reply_with([NUT], draft))
    assert result.reason == "SESSION_LIST" and "PR-0003" in result.answer


def test_only_the_latest_sessions_are_shown(run):
    rows = [session(day, prs=[f"PR-{day}"]) for day in range(28, 21, -1)]
    [result], _, _ = run([("T-23", {})], reply_with(rows))
    assert [f"PR-{day}" in result.answer for day in range(28, 21, -1)] == [True] * 5 + [False] * 2
    assert "\n5건만" in result.answer


def test_sessions_without_an_item_are_listed_last(run):
    """채팅에서 말한 품목은 초안에 저장되기 전까지 빈 목록으로 오므로 빼지 않는다."""
    unsaved = [session(day, "BEFORE_REGISTRATION") for day in range(28, 18, -1)]
    rows = [
        *unsaved,
        session(18, prs=["PR-0018"]),
        session(17, "BEFORE_REGISTRATION", items=["볼트"]),
        session(16, "UNVERIFIED"),
    ]

    def backend(request):
        return reply_with(rows[: int(request.url.params["limit"])])(request)

    [result], _, _ = run([("T-23", {})], backend)
    assert result.answer.splitlines()[1:-1] == [
        "- 2026-12-19 · PR-0018",
        "- 2026-12-18 · 구매요청 등록 전 (볼트)",
        "- 2026-12-17 · 연결된 구매요청을 확인하지 못함",
        "- 2026-12-29 · 구매요청 등록 전",
        "- 2026-12-28 · 구매요청 등록 전",
        "5건만 보여 드립니다. 품목명이나 기간으로 좁힐 수 있습니다.",
    ]


def test_no_session_found_is_said_with_the_condition(run):
    [result], _, _ = run([("T-23", {"item_name": "장갑"})], reply_with([]))
    assert (result.status, result.reason) == ("DONE", "SESSION_NOT_FOUND")
    assert "찾지 못했습니다. (장갑)" in result.answer and "진행 단계" not in result.answer


BOLT = session(29, "BEFORE_REGISTRATION", items=["볼트"])
WAITING = session(29, "UNVERIFIED", items=["볼트"])
BY_NUMBER = {"erp_pr_no": "PR-0003"}
BY_NAME = {"item_name": "너트"}


@pytest.mark.parametrize(
    ("rows", "text", "args", "answered"),
    [
        ([NUT, MOTOR], "지난번 건 어떻게 됐어?", BY_NUMBER, False),
        ([NUT, MOTOR], "지난번 건 어떻게 됐어?", BY_NAME, False),
        # 요청자가 말한 품목명을 덧붙여도 번호는 모델이 고른 것이다.
        ([NUT, MOTOR], "지난번 너트 건 어떻게 됐어?", BY_NUMBER | BY_NAME, False),
        ([BOLT, NUT], "지난번 건 어떻게 됐어?", BY_NUMBER, False),
        ([WAITING, NUT], "지난번 건 어떻게 됐어?", BY_NUMBER, False),
        ([NUT, MOTOR], "지난번 PR-0003 어떻게 됐어?", BY_NUMBER, True),
        ([NUT, MOTOR], "지난번 너트 건 어떻게 됐어?", BY_NAME, True),
        # 요청자가 말한 번호를 모델이 품목명으로 바꿔 찾아도 요청자가 말한 건이다.
        ([NUT, MOTOR], "지난번 PR-0003 어떻게 됐어?", BY_NAME, True),
        # 지난 대화가 한 건뿐이어도 요청자가 말한 건인지는 알 수 없다.
        ([NUT], "지난번 건 어떻게 됐어?", BY_NUMBER, False),
    ],
)
def test_request_the_model_picked_from_sessions_is_asked_back(run, rows, text, args, answered):
    results, _, _ = run([("T-23", {}), ("T-05", args)], reply_with(rows), text)
    assert [r.reason for r in results] == [None] * answered + ["SESSION_LIST"]
    assert results[-1].answer.count("\n- ") == len(rows)
    if answered:
        assert results[0].answer == "[PR-0003]\n업체 추천까지 끝났습니다."
    else:
        assert "업체 추천" not in results[0].answer


def test_first_answer_about_sessions_is_dropped_when_a_status_is_answered(run):
    """상태와 지난 대화를 함께 물으면 상태만 다시 조회해 답하고 목록은 코드가 쓴다."""
    calls = [("T-23", {}), ("T-05", BY_NUMBER)]
    text = "PR-0003 상태랑 지난 대화 목록 보여 줘"
    results, seen, prompts = run(calls, reply_with([NUT, MOTOR]), text)
    assert [r.reason for r in results] == [None, "SESSION_LIST"]
    assert "PR-0017" in results[1].answer
    paths = [request.url.path.rsplit("/", 1)[-1] for request in seen]
    assert paths == ["sessions", "status", "status"]
    assert "지난 대화는" in prompts[-1] and "지난 대화는" not in prompts[0]


def test_unseen_sessions_also_make_a_picked_request_doubtful(run):
    rows = [session(day, prs=["PR-0003"]) for day in range(28, 21, -1)]
    calls = [("T-23", {}), ("T-05", {"erp_pr_no": "PR-0003"})]
    [result], _, _ = run(calls, reply_with(rows), "지난번 건 어떻게 됐어?")
    assert result.reason == "SESSION_LIST"


WEEK = {"from_date": "2026-12-21", "to_date": "2026-12-27"}


@pytest.mark.parametrize(
    ("text", "first", "found"),
    [
        ("저번에 장갑 얘기한 건 어떻게 됐어?", {"item_name": "장갑"}, []),
        ("지난주에 얘기한 건 어떻게 됐어?", WEEK, []),
        # 지난주에는 구매요청이 아닌 얘기만 했다.
        ("지난주에 얘기한 건 어떻게 됐어?", WEEK, [session(24, "UNVERIFIED")]),
    ],
)
def test_request_found_after_dropping_the_condition_is_asked_back(run, text, first, found):
    """처음 조건을 빼고 찾은 건은 요청자가 말한 건이 아니다."""

    def backend(request):
        dropped = not {"itemName", "from"} & set(request.url.params)
        return reply_with([NUT] if dropped else found)(request)

    calls = [("T-23", first), ("T-23", {}), ("T-05", BY_NUMBER)]
    [result], _, _ = run(calls, backend, text)
    assert result.reason == "SESSION_LIST" and "PR-0003" in result.answer
    assert "업체 추천" not in result.answer


@pytest.mark.parametrize(
    ("rows", "text", "names"),
    [
        # 말한 이름으로 못 찾은 뒤 모델이 이름을 바꿔 찾았다.
        ([], "저번에 장갑 얘기한 건 어떻게 됐어?", ["장갑", "글러브"]),
        # 규격이 붙은 품목명은 요청자가 말한 이름으로 확인되지 않는다.
        ([], "지난주에 얘기한 M8볼트 건 어떻게 됐어?", ["볼트"]),
        ([MOTOR], "지난번 건 어떻게 됐어?", ["볼트"]),
    ],
)
def test_picked_request_missing_from_the_sessions_is_offered(run, rows, text, names):
    """지난 대화 목록에 없는 건은 버리면 알 길이 없으므로 후보로 보여 주고 되묻는다."""

    def backend(request):
        missed = request.url.params.get("itemName") == "장갑"
        return reply_with(rows, {"candidates": []} if missed else FOUND)(request)

    calls = [("T-23", {}), *(("T-05", {"item_name": name}) for name in names)]
    choice, listed = run(calls, backend, text)[0]
    assert choice.reason == "TARGET_CHOICE" and "PR-0003" in choice.answer
    assert listed.reason == ("SESSION_LIST" if rows else "SESSION_NOT_FOUND")
    assert "업체 추천" not in choice.answer + listed.answer


def test_missing_request_and_found_session_are_both_told(run):
    calls = [("T-05", {"item_name": "볼트"}), ("T-23", {"item_name": "볼트"})]
    found = [session(26, "BEFORE_REGISTRATION", items=["볼트"])]
    results, _, _ = run(calls, reply_with(found, {"candidates": []}), "볼트 건 어떻게 됐어?")
    assert [r.reason for r in results] == ["TARGET_NOT_FOUND", "SESSION_LIST"]
    assert [len(r.calls) for r in results] == [5, 0]


def test_permission_lost_later_also_hides_the_sessions(run):
    """너트는 다시 조회해야 답할 수 있는데 그때 권한이 거절되면 지난 대화도 보여 주지 않는다."""
    found = reply_with([NUT])

    def backend(request):
        asked.append(request.url.params.get("itemName"))
        if asked.count("너트") > 1:
            return httpx.Response(404, json={"error": {"code": "ANY", "traceId": "t"}})
        if asked[-1] == "없는 것":
            return httpx.Response(200, json={"data": {"candidates": []}})
        return found(request)

    asked = []
    nut = {"erp_pr_no": "PR-0003", "item_name": "너트"}
    calls = [("T-05", nut), ("T-05", {"item_name": "없는 것"}), ("T-23", {})]
    results, _, _ = run(calls, backend, "PR-0003 너트랑 없는 것 어떻게 됐어?")
    assert [(r.reason, r.answer) for r in results] == [("PERMISSION_DENIED", None)]


@pytest.mark.parametrize("change", [{"linkStatus": "NEW"}, {"lastActiveAt": None}, {"prNos": None}])
def test_malformed_sessions_are_not_answered(run, change):
    [result], _, _ = run([("T-23", {})], reply_with([NUT | change]))
    assert (result.status, result.reason, result.answer) == ("STOPPED", "LOOKUP_INVALID", None)


def test_model_is_told_the_date_to_read_a_period(run, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 31, 16, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(requester, "datetime", Clock)
    _, _, prompts = run([("T-23", {})], reply_with([NUT]))
    assert all("오늘은 2027-01-01 금요일" in prompt for prompt in prompts)
