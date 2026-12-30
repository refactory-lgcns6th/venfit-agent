import asyncio
import json
import sqlite3
from contextlib import closing
from typing import get_args

import httpx
import pytest
from langchain.tools import tool
from langchain_core.messages import AIMessage

from venfit_agent.consent import EVENT, splitter
from venfit_agent.harness import ExecutionHarness, RunResult
from venfit_agent.harness.middleware import MAX_TOOL_CALLS
from venfit_agent.harness.state import ToolArtifact
from venfit_agent.intent import Intent
from venfit_agent.orchestration import AgentGraph
from venfit_agent.requester import NOT_SAVED, ROUTES, SHARES, _split_targets, run_intent, run_turn
from venfit_agent.roles import AGENTS

from .fakes.backend import FakePermissions, grant_test_tools
from .fakes.chat import FixedChatModel
from .fakes.http_tools import HttpTools
from .fakes.tools.server import create_app
from .test_orchestration import context

LOOKUP = AIMessage(content="", tool_calls=[{"name": "T-23", "args": {}, "id": "lookup-1"}])
SCOPE = context("requester", None)


def collect(results):
    async def drain():
        return [result async for result in results]

    return asyncio.run(drain())


def run(intent, reply, lookup=grant_test_tools):
    """결과, 모델 호출마다 받은 역할과 문장, 조회 횟수를 돌려준다."""
    seen, lookups = [], []

    @tool("T-23")
    def conversations() -> str:
        """지난 대화 모의 조회."""
        lookups.append(1)
        return "합성 대화"

    def record(messages):
        seen.append((messages[0].text.splitlines()[0], messages[-1].text))
        return reply(messages)

    harness = ExecutionHarness(
        FixedChatModel(reply=record), [conversations], lookup_permissions=lookup
    )
    [result] = asyncio.run(run_intent(AgentGraph(harness), SCOPE, "합성 문장", intent))
    return result, seen, len(lookups)


def test_every_intent_has_a_route_and_only_status_opens_lookups():
    assert set(ROUTES) == set(get_args(Intent))
    assert [intent for intent, (tools, _) in ROUTES.items() if tools] == ["STATUS"]


@pytest.mark.parametrize("intent", ["NEW_REQUEST", "DRAFT_UPDATE"])
def test_purchase_work_goes_to_intake_without_asking_the_requester_model(intent):
    result, seen, _ = run(intent, lambda _: AIMessage(content="희망 입고일을 알려주세요."))
    assert (result.status, result.path) == ("DONE", ("requester", "intake"))
    assert seen == [(AGENTS["intake"].name, "합성 문장")]


def test_status_question_can_look_up_and_stays_with_the_requester():
    result, _, lookups = run(
        "STATUS", lambda m: AIMessage(content="견적 단계") if m[-1].type == "tool" else LOOKUP
    )
    assert (result.status, result.path, lookups) == ("DONE", ("requester",), 1)


@pytest.mark.parametrize("intent", ["GENERAL", "OUT_OF_SCOPE"])
def test_other_questions_never_look_up_or_hand_off(intent):
    checked = []

    async def lookup(scope):
        checked.append(scope)
        return await grant_test_tools(scope)

    result, _, _ = run(intent, lambda _: AIMessage(content="설명"), lookup)
    assert (result.status, result.path, checked) == ("DONE", ("requester",), [])

    result, _, lookups = run(intent, lambda _: LOOKUP)
    assert (result.status, result.reason, lookups) == ("STOPPED", "TOOL_NOT_ALLOWED", 0)

    result, _, _ = run(intent, lambda _: AIMessage(content='{"delegate_to":"intake"}'))
    assert (result.reason, result.path) == ("AGENT_HANDOFF_NOT_ALLOWED", ("requester",))


def test_handoff_stops_before_any_model_call_when_permission_is_gone():
    async def revoked(_):
        return None

    result, seen, _ = run("NEW_REQUEST", lambda _: AIMessage(content="접수"), revoked)
    assert (result.status, result.reason, seen) == ("STOPPED", "PERMISSION_DENIED", [])


def test_status_answer_without_a_lookup_is_thrown_away():
    result, _, lookups = run("STATUS", lambda _: AIMessage(content="현재 견적 단계입니다."))
    assert (result.status, result.reason, lookups) == ("STOPPED", "LOOKUP_REQUIRED", 0)
    assert result.answer is None


@pytest.mark.parametrize("registered", [[], ["T-26"]])
def test_status_question_stops_before_the_model_when_nothing_can_be_looked_up(registered):
    seen = []

    @tool("T-26")
    def records() -> str:
        """품목행이 있어야 열리는 모의 조회."""
        return "합성 기록"

    harness = ExecutionHarness(
        FixedChatModel(reply=lambda m: seen.append(m) or AIMessage(content="견적 단계")),
        [records] if registered else [],
        lookup_permissions=grant_test_tools,
    )
    [result] = asyncio.run(run_intent(AgentGraph(harness), SCOPE, "어디까지 됐어?", "STATUS"))
    assert (result.status, result.reason, seen) == ("STOPPED", "LOOKUP_UNAVAILABLE", [])


def ask_status(*args, **kwargs):
    """결과가 하나인 상태 질문."""
    [result] = ask_statuses(*args, **kwargs)
    return result


def ask_statuses(
    tmp_path, args, name="T-05", reply=None, focus="", text="어디까지 됐어?", **change
):
    """더미 도구 API를 한 번 부르고, 받은 자료를 그대로 답하는 모델로 실행한다."""
    scope = SCOPE.model_copy(
        update={"actor_id": "local-requester", "purchase_request_id": "pr-demo", **change}
    )
    api = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite")))
    harness = ExecutionHarness(
        FixedChatModel(
            reply=reply
            or (lambda m: AIMessage(m[-1].text) if m[-1].type == "tool" else call(args, name))
        ),
        api.requester_tools(),
        lookup_permissions=FakePermissions(scope),
    )
    return asyncio.run(run_intent(AgentGraph(harness), scope, text, "STATUS", focus=focus))


def call(args, name="T-05"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"status-{args}"}])


def lookups(result):
    return [record.name for record in result.calls if record.name != "model"]


@pytest.mark.parametrize("args", [{}, {"erp_pr_no": "PR-0001"}])
def test_requester_gets_the_looked_up_stage_of_their_own_request(tmp_path, args):
    result = ask_status(tmp_path, args)
    assert (result.status, result.path) == ("DONE", ("requester",))
    lines = json.loads(result.answer)["status"]["lines"]
    assert [(line["itemName"], line["stage"]) for line in lines] == [
        ("밸브", "QUOTATION"),
        ("볼트", "WAITING"),
    ]


@pytest.mark.parametrize("args", [{"item_name": "너트"}, {"erp_pr_no": "PR-0003"}])
@pytest.mark.parametrize("line", [None, "line-10"])
def test_single_match_is_looked_up_without_asking_back(tmp_path, args, line):
    result = ask_status(tmp_path, args, purchase_request_line_id=line)
    assert (result.status, result.reason, lookups(result)) == ("DONE", None, ["T-05"] * 2)
    assert result.scope.purchase_request_id == "pr-3"
    assert result.scope.purchase_request_line_id is None
    label, _, data = result.answer.partition("\n")
    lines = json.loads(data)["status"]["lines"]
    assert label == "[PR-0003]"
    assert {line["purchaseRequestId"] for line in lines} == {"pr-3"}
    assert {record.parent_id for record in result.calls} == {s.span_id for s in result.steps}


def test_second_lookup_is_still_told_its_share(tmp_path):
    prompts = []

    def reply(messages):
        prompts.append(messages[0].text)
        done = messages[-1].type == "tool"
        return AIMessage(messages[-1].text) if done else call({"item_name": "너트"})

    result = ask_status(tmp_path, {}, reply=reply, focus="합성 몫")
    assert result.scope.purchase_request_id == "pr-3" and len(prompts) == 4
    assert all("합성 몫" in prompt for prompt in prompts)


@pytest.mark.parametrize(
    ("second", "reason"),
    [(AIMessage("견적 단계입니다."), "LOOKUP_REQUIRED"), (call({}, "T-23"), "TOOL_NOT_ALLOWED")],
)
def test_single_match_is_not_answered_without_its_own_status(tmp_path, second, reason):
    replies = iter([call({"item_name": "너트"}), AIMessage("견적 단계입니다."), second])
    result = ask_status(tmp_path, {}, reply=lambda _: next(replies))
    assert (result.status, result.reason, result.answer) == ("STOPPED", reason, None)


def test_single_match_is_blocked_when_its_permission_is_gone(tmp_path):
    result = ask_status(tmp_path, {"erp_pr_no": "PR-0005"})
    assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
    assert (result.answer, result.artifacts) == (None, ())


def test_second_lookup_shares_the_tool_call_limit(tmp_path):
    name, number = {"item_name": "너트"}, {"erp_pr_no": "PR-0003"}
    found = [call(args) for args in (name, number, name | number)] + [call({}, "T-23")]
    batch = [m.tool_calls[0] | {"id": f"{i}-{n}"} for n, m in enumerate(found) for i in range(3)]
    assert len(batch) == MAX_TOOL_CALLS
    replies = iter([AIMessage("", tool_calls=batch), AIMessage("견적 단계입니다."), call({})])
    result = ask_status(tmp_path, {}, reply=lambda _: next(replies))
    assert (result.status, result.reason, result.answer) == ("STOPPED", "TOOL_CALL_LIMIT", None)
    assert len(lookups(result)) == MAX_TOOL_CALLS


def ask_several(tmp_path, *searches, **change):
    """첫 실행에서 여러 조건으로 찾고, 이어지는 실행에서는 조건 없이 조회하는 모델로 실행한다."""
    prompts = []

    def reply(messages):
        done = [m for m in messages if m.type == "tool"]
        first = len(prompts) <= len(searches)
        prompts.append(messages[0].text)
        if first:
            return call(searches[len(done)]) if len(done) < len(searches) else AIMessage("섞인 답")
        return AIMessage(done[-1].text) if done else call({})

    return ask_statuses(tmp_path, {}, reply=reply, **change), prompts


@pytest.mark.parametrize("line", [None, "line-10"])
@pytest.mark.parametrize("number", ["PR-0001", "PR-0003"])
def test_every_named_request_is_answered_apart(tmp_path, number, line):
    other = "PR-0003" if number == "PR-0001" else "PR-0001"
    results, prompts = ask_several(
        tmp_path, {"erp_pr_no": number}, {"erp_pr_no": other}, purchase_request_line_id=line
    )
    assert [(r.status, r.reason) for r in results] == [("DONE", None)] * 2
    ids = {"PR-0001": "pr-demo", "PR-0003": "pr-3"}
    for result, asked in zip(results, [number, other], strict=True):
        label, _, data = result.answer.partition("\n")
        lines = json.loads(data)["status"]["lines"]
        assert label == f"[{asked}]" and result.scope.purchase_request_id == ids[asked]
        assert {line["purchaseRequestId"] for line in lines} == {ids[asked]}
    # 첫 조회의 기록은 한 번만 남고, 이어진 실행은 어느 건을 답할지 지시받는다.
    assert [len(lookups(r)) for r in results] == [3, 1]
    spans = [record.span_id for r in results for record in (*r.calls, *r.steps)]
    assert len(spans) == len(set(spans))
    told = [f"이번에 답할 구매요청은 {asked}이다" for asked in (number, other)]
    assert [[text in prompt for text in told] for prompt in prompts] == (
        [[False, False]] * 3 + [[True, False]] * 2 + [[False, True]] * 2
    )


def test_same_request_found_twice_is_answered_once(tmp_path):
    results, _ = ask_several(tmp_path, {"item_name": "너트"}, {"erp_pr_no": "PR-0003"})
    assert [r.scope.purchase_request_id for r in results] == ["pr-3"]


def test_current_request_nobody_searched_for_is_left_out(tmp_path):
    results, _ = ask_several(tmp_path, {}, {"item_name": "너트"})
    assert [r.answer.partition("\n")[0] for r in results] == ["[PR-0003]"]


@pytest.mark.parametrize(
    ("text", "reasons"),
    [
        ("PR-0001이랑 밸브 건 어떻게 됐어?", [None, "TARGET_CHOICE"]),
        ("pr-0001, 밸브 건", [None, "TARGET_CHOICE"]),
        ("PR-00012랑 밸브 건", ["TARGET_CHOICE"]),
        ("SPR-0001이랑 밸브 건", ["TARGET_CHOICE"]),
        ("지난 밸브 건 어떻게 됐어?", ["TARGET_CHOICE"]),
    ],
)
def test_number_the_requester_said_is_answered_even_among_other_matches(tmp_path, text, reasons):
    results, _ = ask_several(tmp_path, {"erp_pr_no": "PR-0001"}, {"item_name": "밸브"}, text=text)
    assert [r.reason for r in results] == reasons
    assert "PR-0011" in results[-1].answer
    # 이미 답한 건은 되묻는 목록에서 뺀다.
    assert ("PR-0001" in results[-1].answer) == (len(results) == 1)


@pytest.mark.parametrize(
    ("search", "listed"),
    [
        ({"erp_pr_no": "PR-0001"}, "PR-0001"),
        ({"item_name": "시험밸브"}, "시험밸브"),
        ({"item_name": "모터"}, "PR-0017"),
    ],
)
def test_found_requests_are_listed_when_another_is_missing(tmp_path, search, listed):
    create_app(tmp_path / "demo.sqlite")
    with closing(sqlite3.connect(tmp_path / "demo.sqlite")) as db, db:
        db.execute(
            "UPDATE demo SET doc = json_set(doc, '$.itemName', '시험밸브') WHERE id = 'line-10'"
        )
    results, _ = ask_several(tmp_path, search, {"erp_pr_no": "PR-9999"})
    assert [r.reason for r in results] == ["TARGET_CHOICE"]
    assert f"\n- {listed}" in results[0].answer


@pytest.mark.parametrize("number", ["PR-0001", "PR-0003"])
def test_number_the_requester_said_is_answered_when_another_is_missing(tmp_path, number):
    searches = [{"erp_pr_no": "PR-9999"}, {"erp_pr_no": number}, {"item_name": "펌프씰"}]
    text = f"{number}이랑 PR-9999, 펌프씰 건 어떻게 됐어?"
    results, _ = ask_several(tmp_path, *searches, text=text)
    assert [r.reason for r in results] == [None, "TARGET_NOT_FOUND"]
    labels = [r.answer.partition("\n")[0] for r in results]
    assert labels == [f"[{number}]", "[PR-9999, 펌프씰]"]
    assert [len(lookups(r)) for r in results] == [4, 0]


@pytest.mark.parametrize(
    "miss", [{"erp_pr_no": "PR-0003", "item_name": "펌프씰"}, {"erp_pr_no": "pr-0003"}]
)
def test_answered_number_is_not_reported_missing(tmp_path, miss):
    results, _ = ask_several(tmp_path, miss, {"erp_pr_no": "PR-0003"}, text="PR-0003 어떻게 됐어?")
    assert [(r.reason, r.answer.partition("\n")[0]) for r in results] == [(None, "[PR-0003]")]


def test_answer_question_and_missing_notice_come_together(tmp_path):
    searches = [{"erp_pr_no": "PR-0003"}, {"item_name": "모터"}, {"erp_pr_no": "PR-9999"}]
    results, _ = ask_several(tmp_path, *searches, text="PR-0003, 모터 건, PR-9999 어떻게 됐어?")
    assert [r.reason for r in results] == [None, "TARGET_CHOICE", "TARGET_NOT_FOUND"]
    assert "PR-0003" not in results[1].answer


@pytest.mark.parametrize("name_first", [True, False])
def test_known_number_labels_the_answer_instead_of_the_item(tmp_path, name_first):
    create_app(tmp_path / "demo.sqlite")
    with closing(sqlite3.connect(tmp_path / "demo.sqlite")) as db, db:
        db.execute(
            "UPDATE demo SET doc = json_set(doc, '$.itemName', '시험밸브') WHERE id = 'line-10'"
        )
    searches = [{"item_name": "시험밸브"}, {"erp_pr_no": "PR-0001"}, {"item_name": "너트"}]
    if not name_first:
        searches[:2] = searches[1::-1]
    results, _ = ask_several(tmp_path, *searches)
    assert [r.answer.partition("\n")[0] for r in results] == ["[PR-0001]", "[PR-0003]"]


def test_model_cannot_pick_a_match_without_a_pr_number(tmp_path):
    create_app(tmp_path / "demo.sqlite")
    with closing(sqlite3.connect(tmp_path / "demo.sqlite")) as db, db:
        db.execute("UPDATE demo SET doc = json_set(doc, '$.erpPrNo', NULL) WHERE id = 'pr-3'")
        db.execute(
            "UPDATE demo SET doc = json_set(doc, '$.itemName', '특수모터') WHERE id = 'line-50'"
        )
    results, _ = ask_several(tmp_path, {"item_name": "모터"}, {"item_name": "특수모터"})
    assert [r.reason for r in results] == ["TARGET_CHOICE"]
    assert "PR 번호 없음" in results[0].answer


def test_same_match_listed_twice_is_one_request():
    row = {"purchaseRequestId": "pr-3", "erpPrNo": "PR-0003"}
    found = ToolArtifact("T-05", {"candidates": [row, row]}, {"item_name": "너트"})
    result = RunResult(SCOPE, "DONE", (), (found,))
    assert _split_targets(result, "너트 건") == ({"pr-3": (row, "PR-0003")}, [], [])


def test_clear_request_is_answered_and_only_the_unclear_one_is_asked_back(tmp_path):
    results, _ = ask_several(tmp_path, {"item_name": "너트"}, {"item_name": "모터"})
    assert [r.reason for r in results] == [None, "TARGET_CHOICE"]
    assert results[0].answer.startswith("[PR-0003]\n")
    assert "PR-0017" in results[1].answer and "PR-0003" not in results[1].answer
    assert "섞인 답" not in results[0].answer + results[1].answer
    assert lookups(results[1]) == []


@pytest.mark.parametrize("denied_first", [False, True])
def test_one_request_without_permission_does_not_hide_the_other(tmp_path, denied_first):
    searches = [{"item_name": "너트"}, {"erp_pr_no": "PR-0027"}]
    results, _ = ask_several(tmp_path, *(searches[::-1] if denied_first else searches))
    allowed, denied = results[::-1] if denied_first else results
    assert allowed.reason is None and allowed.answer.startswith("[PR-0003]\n")
    assert (denied.reason, denied.answer, denied.artifacts) == ("PERMISSION_DENIED", None, ())


def test_match_without_a_pr_number_is_labeled_by_the_search(tmp_path):
    create_app(tmp_path / "demo.sqlite")
    with closing(sqlite3.connect(tmp_path / "demo.sqlite")) as db, db:
        db.execute("UPDATE demo SET doc = json_set(doc, '$.erpPrNo', NULL) WHERE id = 'pr-3'")
    results, _ = ask_several(tmp_path, {"item_name": "너트"}, {"erp_pr_no": "PR-0001"})
    assert [r.answer.partition("\n")[0] for r in results] == ["[너트]", "[PR-0001]"]


def test_several_requests_share_the_tool_call_limit(tmp_path):
    searches = [{"erp_pr_no": "PR-0003"}, {"erp_pr_no": "PR-0001"}]
    batch = [
        call(args).tool_calls[0] | {"id": f"{n}-{i}"}
        for n, args in enumerate(searches)
        for i in range(3)
    ]
    batch += [call({}, "T-23").tool_calls[0] | {"id": f"talk-{i}"} for i in range(3)]
    batch += [call({"item_name": "너트"}).tool_calls[0] | {"id": f"nut-{i}"} for i in range(2)]
    assert len(batch) == MAX_TOOL_CALLS - 1
    replies = iter(
        [
            AIMessage("", tool_calls=batch),
            AIMessage("섞인 답"),
            call({}),
            AIMessage("견적"),
            call({}),
        ]
    )
    results = ask_statuses(tmp_path, {}, reply=lambda _: next(replies))
    assert [r.reason for r in results] == [None, "TOOL_CALL_LIMIT"]


def test_match_without_a_pr_number_is_still_listed(tmp_path):
    create_app(tmp_path / "demo.sqlite")
    with closing(sqlite3.connect(tmp_path / "demo.sqlite")) as db, db:
        db.execute("UPDATE demo SET doc = json_set(doc, '$.erpPrNo', NULL) WHERE id = 'pr-27'")
    result = ask_status(tmp_path, {"item_name": "볼트"})
    assert result.reason == "TARGET_CHOICE" and "\n- PR 번호 없음" in result.answer


def test_several_matches_are_asked_back_with_only_my_requests(tmp_path):
    result = ask_status(tmp_path, {"item_name": "볼트"})
    assert (result.status, result.reason, lookups(result)) == ("DONE", "TARGET_CHOICE", ["T-05"])
    numbers = [row["erpPrNo"] for row in result.artifacts[0].data["candidates"]]
    assert len(numbers) > 1 and all(number in result.answer for number in numbers)
    assert all(int(number.removeprefix("PR-")) % 2 for number in numbers)  # 더미는 홀수만 본인 요청


@pytest.mark.parametrize("picked", [{}, {"erp_pr_no": "PR-0027"}])
def test_model_cannot_pick_one_of_several_matches(tmp_path, picked):
    def reply(messages):
        looked = sum(message.type == "tool" for message in messages)
        return [call({"item_name": "볼트"}), call(picked), AIMessage("견적 단계입니다.")][looked]

    result = ask_status(tmp_path, {}, reply=reply)
    assert (result.reason, lookups(result)) == ("TARGET_CHOICE", ["T-05"] * 2)
    assert "견적 단계" not in result.answer
    assert len(result.artifacts) == 1 and len(result.artifacts[0].data["candidates"]) > 1


@pytest.mark.parametrize(
    ("retry", "reason"),
    [({}, "TARGET_NOT_FOUND"), ({"erp_pr_no": "PR-0001"}, "TARGET_CHOICE")],
)
def test_stage_found_after_a_miss_is_not_used(tmp_path, retry, reason):
    replies = iter([call({"erp_pr_no": "1번"}), call(retry), AIMessage("견적 단계입니다.")])
    result = ask_status(tmp_path, {}, reply=lambda _: next(replies))
    assert (result.status, result.reason) == ("DONE", reason)
    assert "알려 주세요" in result.answer and "견적 단계" not in result.answer


def test_other_request_found_after_a_miss_is_asked_back(tmp_path):
    tries = [call({"item_name": "펌프씰"}), call({"item_name": "너트"})]
    replies = iter([*tries, AIMessage("견적 단계입니다."), call({}), AIMessage("견적 단계입니다.")])
    result = ask_status(tmp_path, {}, reply=lambda _: next(replies))
    assert (result.reason, lookups(result)) == ("TARGET_CHOICE", ["T-05"] * 2)
    assert "PR-0003" in result.answer and "견적 단계" not in result.answer


def test_match_is_kept_when_the_second_lookup_misses(tmp_path):
    first, second = call({"item_name": "너트"}), call({"item_name": "너트 M8 건"})
    replies = iter([first, AIMessage("찾았습니다."), second, AIMessage("없습니다.")])
    result = ask_status(tmp_path, {}, reply=lambda _: next(replies))
    assert (result.reason, lookups(result)) == ("TARGET_CHOICE", ["T-05"] * 2)
    assert "PR-0003" in result.answer
    assert [row["erpPrNo"] for row in result.artifacts[0].data["candidates"]] == ["PR-0003"]


def test_unused_t05_fields_may_be_null(tmp_path, monkeypatch):
    request = HttpTools.request

    async def with_nulls(*args, **kwargs):
        return {"candidates": None, "status": None} | await request(*args, **kwargs)

    monkeypatch.setattr(HttpTools, "request", with_nulls)
    assert (result := ask_status(tmp_path, {})).reason is None and "QUOTATION" in result.answer

    lookup = iter([call({"item_name": "펌프씰"}), call({"item_name": "너트"}), AIMessage("견적")])
    assert ask_status(tmp_path, {}, reply=lambda _: next(lookup)).reason == "TARGET_CHOICE"


@pytest.mark.parametrize("empty", [{"candidates": None, "status": None}, {}])
def test_missing_candidates_mean_not_found(tmp_path, monkeypatch, empty):
    request = HttpTools.request

    async def without_candidates(self, method, path, *args, **kwargs):
        data = await request(self, method, path, *args, **kwargs)
        return empty if path.endswith("/status") else data

    monkeypatch.setattr(HttpTools, "request", without_candidates)
    assert ask_status(tmp_path, {"erp_pr_no": "PR-9999"}).reason == "TARGET_NOT_FOUND"


def test_stopped_run_stays_stopped_even_with_matches(tmp_path):
    replies = iter([call({"item_name": "볼트"}), call({}, "T-26")])
    result = ask_status(tmp_path, {}, reply=lambda _: next(replies))
    assert (result.status, result.reason, result.answer) == ("STOPPED", "TOOL_NOT_ALLOWED", None)


def test_someone_elses_request_looks_the_same_as_a_missing_one(tmp_path):
    def reply(number):
        return lambda m: (
            AIMessage("납품 완료입니다.") if m[-1].type == "tool" else call({"erp_pr_no": number})
        )

    results = [ask_status(tmp_path, {}, reply=reply(n)) for n in ("PR-0002", "PR-9999")]
    assert {(r.status, r.reason) for r in results} == {("DONE", "TARGET_NOT_FOUND")}
    assert results[0].answer == results[1].answer and "납품 완료" not in results[0].answer
    assert results[0].artifacts == results[1].artifacts


@pytest.mark.parametrize(
    "change",
    [
        {"purchase_request_id": "pr-2"},
        {"purchase_request_line_id": "line-20"},
        {"actor_id": "revoked"},
    ],
)
def test_status_of_a_request_outside_my_permission_is_blocked(tmp_path, change):
    result = ask_status(tmp_path, {}, **change)
    assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
    assert (result.answer, result.artifacts) == (None, ())
    assert all(call.status == "BLOCKED" for call in result.calls)


def test_work_records_open_once_the_line_is_known(tmp_path):
    result = ask_status(tmp_path, {}, "T-26", purchase_request_line_id="line-10")
    assert result.status == "DONE" and "밸브 견적 회신 도착" in result.answer
    assert "볼트" not in result.answer

    result = ask_status(tmp_path, {}, "T-26")
    assert (result.status, result.reason) == ("STOPPED", "TOOL_NOT_ALLOWED")


def turn(
    intents, reply=None, has_draft=False, lookup=grant_test_tools, *, text="합성 문장", split=None
):
    """섞인 말을 실행한다. 결과와, 모델 호출마다 받은 (역할, 지시문, 문장)을 돌려준다."""
    seen = []

    @tool("T-23")
    def conversations() -> str:
        """지난 대화 모의 조회."""
        return "합성 대화"

    def record(messages):
        prompt = messages[0].text
        seen.append((prompt.splitlines()[0], prompt, messages[1].text))
        if reply:
            return reply(messages)
        status = "지난 요청과 대화" in prompt and messages[-1].type != "tool"
        return LOOKUP if status else AIMessage(content="답변")

    harness = ExecutionHarness(
        FixedChatModel(reply=record), [conversations], lookup_permissions=lookup
    )

    def divide(messages):
        assert messages[1].text == text
        return split if isinstance(split, AIMessage) else AIMessage(json.dumps(split))

    results = collect(
        run_turn(
            AgentGraph(harness),
            SCOPE,
            text,
            intents,
            has_draft=has_draft,
            splitter=splitter(FixedChatModel(reply=divide)),
        )
    )
    return results, seen


def test_mixed_message_is_handled_part_by_part_with_intake_last():
    results, seen = turn(["NEW_REQUEST", "STATUS", "GENERAL", "NEW_REQUEST"])
    assert [(r.status, r.path) for r in results] == [
        ("DONE", ("requester",)),
        ("DONE", ("requester",)),
        ("DONE", ("requester", "intake")),
    ]
    assert [lookups(r) for r in results] == [[], ["T-23"], []]
    requester, intake = AGENTS["requester"].name, AGENTS["intake"].name
    assert [role for role, _, _ in seen] == [requester] * 3 + [intake]
    assert {text for _, _, text in seen} == {"합성 문장"}


def test_each_part_is_told_only_its_own_share():
    _, seen = turn(["GENERAL", "STATUS", "NEW_REQUEST"])
    shares = ["용어, 규격, 절차", "지난 요청과 대화", "지난 요청과 대화", "새로 사 달라는"]
    for (_, prompt, _), mine in zip(seen, shares, strict=True):
        assert [share for share in dict.fromkeys(shares) if share in prompt] == [mine]


@pytest.mark.parametrize("intents", [["GENERAL"], ["GENERAL", "GENERAL"]])
def test_single_part_gets_no_share_note(intents):
    results, seen = turn(intents)
    assert len(results) == len(seen) == 1 and "다음 부분만" not in seen[0][1]


@pytest.mark.parametrize(
    ("intents", "path"),
    [
        (["DRAFT_UPDATE", "NEW_REQUEST"], ("requester", "intake")),
        (["OUT_OF_SCOPE", "GENERAL"], ("requester",)),
    ],
)
def test_intents_on_the_same_route_run_once(intents, path):
    results, seen = turn(intents, has_draft=True)
    assert [r.path for r in results] == [path] and len(seen) == 1


def test_finished_part_is_returned_before_the_next_one_starts():
    seen = []
    harness = ExecutionHarness(
        FixedChatModel(reply=lambda m: seen.append(m) or AIMessage("답변")),
        lookup_permissions=grant_test_tools,
    )

    async def first():
        results = run_turn(
            AgentGraph(harness),
            SCOPE,
            "합성 문장",
            ["GENERAL", "NEW_REQUEST"],
            has_draft=False,
            splitter=harness,
        )
        result = await anext(results)
        await results.aclose()
        return result

    assert asyncio.run(first()).path == ("requester",) and len(seen) == 1


def test_one_failed_part_does_not_drop_the_others():
    async def revoked(_):
        return None

    results, _ = turn(["GENERAL", "NEW_REQUEST"], lookup=revoked)
    assert [(r.status, r.reason, r.answer) for r in results] == [
        ("DONE", None, "답변"),
        ("STOPPED", "PERMISSION_DENIED", None),
    ]

    # 조회하지 않은 상태 답변은 버리지만, 뒤의 요청 접수는 이어서 처리한다.
    results, _ = turn(["STATUS", "NEW_REQUEST"], lambda _: AIMessage(content="답변"))
    assert [(r.reason, r.answer) for r in results] == [
        ("LOOKUP_REQUIRED", None),
        (None, f"답변\n\n{NOT_SAVED}"),
    ]


def test_finished_status_answer_stays_when_permission_is_lost_later():
    async def lookup(scope):
        return None if scope.agent_id == "intake" else await grant_test_tools(scope)

    results, seen = turn(["STATUS", "NEW_REQUEST"], lookup=lookup)
    assert [(r.reason, r.answer) for r in results] == [(None, "답변"), ("PERMISSION_DENIED", None)]
    assert AGENTS["intake"].name not in [role for role, _, _ in seen]


MIXED = "M8  볼트 1,000개랑 장갑 사고 설비 점검도 해 줘. 볼트는 다음 주까지"
BOLT = {
    "quotes": ["M8 볼트 1,000개", "다음 주까지"],
    "itemName": "볼트",
    "requestedQty": "1,000",
    "requestedUom": "개",
}


def divided(lines=(BOLT,), excluded=("설비 점검",), registered=()):
    return {"lines": lines, "excluded": excluded, "registeredChanges": registered}


@pytest.mark.parametrize(
    ("intents", "has_draft"),
    [(["NEW_REQUEST"], False), (["NEW_REQUEST"], True), (["NEW_REQUEST", "DRAFT_UPDATE"], False)],
)
def test_goods_mixed_with_services_wait_for_consent(intents, has_draft):
    gloves = {"quotes": ["장갑"], "itemName": "장갑", "requestedQty": None, "requestedUom": None}
    split = divided([BOLT, gloves])
    results, seen = turn([*intents, "OUT_OF_SCOPE"], has_draft=has_draft, text=MIXED, split=split)
    assert [(r.status, r.reason) for r in results] == [
        ("DONE", None),
        ("DONE", "SCOPE_CONSENT_REQUIRED"),
    ]
    # 동의하기 전에는 요청 접수를 부르지 않는다.
    assert [role for role, _, _ in seen] == [AGENTS["requester"].name]
    [event] = results[1].artifacts
    raw = "M8 볼트 1,000개 다음 주까지"
    assert (event.tool_id, event.data) == (
        EVENT,
        {
            "includedLines": [
                {
                    "rawText": raw,
                    "itemName": "볼트",
                    "requestedQty": "1000",
                    "requestedUom": "개",
                },
                {
                    "rawText": "장갑",
                    "itemName": "장갑",
                    "requestedQty": None,
                    "requestedUom": None,
                },
            ],
            "excludedServices": ["설비 점검"],
        },
    )
    assert results[1].answer.splitlines()[:-1] == [
        "접수할 품목",
        f"- 볼트 1000개 (말씀하신 내용: {raw})",
        "- 장갑 수량 확인 필요 (말씀하신 내용: 장갑)",
        "접수하지 않는 일",
        "- 설비 점검",
    ]
    assert [call.name for call in results[1].calls] == ["model"]


def goods(*quotes, item="볼트", qty=None, uom=None):
    return {"quotes": quotes, "itemName": item, "requestedQty": qty, "requestedUom": uom}


@pytest.mark.parametrize(
    ("said", "qty", "uom", "expected"),
    [
        ("볼트 2.5kg", "2.5", "kg", ("2.5", "kg")),
        ("볼트 두 개", "2", "개", ("2", "개")),
        ("M8 볼트 열개", "10", "개", ("10", "개")),
        ("볼트 두 개", "3", "개", (None, "개")),
        ("볼트 열두 개", "2", "개", (None, "개")),
        ("볼트 열 두 개", "2", "개", (None, "개")),
        ("10mm 호스 5m", "5", "m", ("5", "m")),
        ("10mm 호스 5m", "10", "m", (None, "m")),
        ("10개입 볼트 2박스", "10", "개", (None, "개")),
        ("10개들이 볼트 2박스", "10", "개", (None, "개")),
        ("3개월 쓸 볼트 10개", "3", "개", (None, "개")),
        ("볼트 10개", "500", "개", (None, "개")),
        ("볼트 5~10개", "10", "개", (None, "개")),
        ("볼트 5-10개", "10", "개", (None, "개")),
        ("볼트 5개 ~ 10개", "5", "개", (None, "개")),
        ("볼트 두~세 개", "3", "개", (None, "개")),
        ("볼트 두 개~세 개", "2", "개", (None, "개")),
        ("볼트 10개쯤", "10", "개", (None, "개")),
        ("볼트 10개 정도", "10", "개", (None, "개")),
        ("볼트 약 10개", "10", "개", (None, "개")),
        ("볼트 약10개", "10", "개", (None, "개")),
        ("약 10개 볼트", "10", "개", (None, "개")),
        ("볼트 대략 두 개", "2", "개", (None, "개")),
        ("볼트 대략10개", "10", "개", (None, "개")),
        ("볼트 한 10개", "10", "개", (None, "개")),
        ("볼트 한10개", "10", "개", (None, "개")),
        ("볼트 대충 10개", "10", "개", (None, "개")),
        ("볼트 얼추 10개", "10", "개", (None, "개")),
        ("볼트 10개가량", "10", "개", (None, "개")),
        ("볼트 10개 내외", "10", "개", (None, "개")),
        ("볼트 10개 안팎", "10", "개", (None, "개")),
        ("볼트 10개 남짓", "10", "개", (None, "개")),
        ("볼트 10개 전후", "10", "개", (None, "개")),
        ("볼트 백열 두 개", "2", "개", (None, "개")),
        ("볼트(약 10개)", "10", "개", (None, "개")),
        ("볼트/한 10개", "10", "개", (None, "개")),
        ("볼트(두 세 개)", "3", "개", (None, "개")),
        ("볼트(10개)", "10", "개", ("10", "개")),
        ("볼트 2,3개", "2,3", "개", (None, "개")),
        ("볼트 2, 3개", "3", "개", (None, "개")),
        ("볼트 10,20개", "20", "개", (None, "개")),
        ("볼트 6205, 3개", "3", "개", ("3", "개")),
        ("볼트 M8, 3개", "3", "개", ("3", "개")),
        ("볼트 1/2, 10개", "10", "개", ("10", "개")),
        ("볼트 M8×20, 30개", "30", "개", ("30", "개")),
        ("볼트 M8 x 20, 30개", "30", "개", ("30", "개")),
        ("볼트 M8*20,10개", "10", "개", ("10", "개")),
        ("볼트 #20, 30개", "30", "개", ("30", "개")),
        ("볼트 길이 50, 10개", "10", "개", ("10", "개")),
        ("볼트 길이 10, 200개", "200", "개", ("200", "개")),
        ("볼트 20,10개", "2010", "개", (None, "개")),
        ("볼트 1,2,3개", "3", "개", (None, "개")),
        ("볼트(2, 3개)", "3", "개", (None, "개")),
        ("볼트 두 세 개", "3", "개", (None, "개")),
        ("볼트 스물 두 개", "2", "개", (None, "개")),
        ("볼트 시약 10개", "10", "개", ("10", "개")),
        ("볼트 필요한 10개", "10", "개", ("10", "개")),
        ("볼트 0개", "0", "개", (None, "개")),
        ("볼트 1.2345kg", "2345", "kg", (None, "kg")),
        ("M8 볼트", "8", None, (None, None)),
        ("볼트 10", "10", None, (None, None)),
        ("볼트", "500", "박스", (None, None)),
        ("볼트 10개", "열 개쯤", "개", (None, "개")),
    ],
)
def test_quantity_is_kept_only_when_the_requester_said_it(said, qty, uom, expected):
    split = divided([goods(said, item="호스" if "호스" in said else "볼트", qty=qty, uom=uom)])
    text = f"{said} 사고 설비 점검도 해 줘"
    results, _ = turn(["NEW_REQUEST", "OUT_OF_SCOPE"], text=text, split=split)
    [line] = results[1].artifacts[0].data["includedLines"]
    assert (line["requestedQty"], line["requestedUom"]) == expected
    assert ("수량 확인 필요" in results[1].answer) == (expected[0] is None)


@pytest.mark.parametrize(
    ("text", "quotes", "uom"),
    [
        ("필요한 건 볼트 10개입니다. 설비 점검도 부탁드립니다", ["볼트 10개"], "개"),
        ("볼트 10박스입니다. 설비 점검도 부탁드립니다", ["볼트 10박스"], "박스"),
        ("볼트-10개, 설비 점검", ["볼트", "10개"], "개"),
        ("볼트 10개~ 설비 점검도요~", ["볼트 10개"], "개"),
    ],
)
def test_text_around_the_quantity_does_not_block_consent(text, quotes, uom):
    split = divided([goods(*quotes, qty="10", uom=uom)])
    results, _ = turn(["NEW_REQUEST", "OUT_OF_SCOPE"], text=text, split=split)
    assert results[1].reason == "SCOPE_CONSENT_REQUIRED"
    assert results[1].artifacts[0].data["includedLines"][0]["requestedQty"] == "10"


def test_quantity_said_only_for_the_service_does_not_support_a_cut_quote():
    split = divided([goods("볼트", "두 개", qty="2", uom="개")], ["설비 두 개 점검"])
    text = "볼트 열두 개 사고 설비 두 개 점검해 줘"
    results, _ = turn(["NEW_REQUEST", "OUT_OF_SCOPE"], text=text, split=split)
    assert results[1].reason == "SCOPE_RESTATE_REQUIRED"


@pytest.mark.parametrize(
    ("said", "cut", "qty", "uom"),
    [
        ("볼트 열두 개", "두 개", "2", "개"),
        ("3개월 쓸 볼트 10개", "3개", "3", "개"),
        ("10개입 볼트 2박스", "10개", "10", "개"),
        ("10mm 볼트 5m", "10m", "10", "m"),
        ("볼트 5~10개", "10개", "10", "개"),
        ("볼트(약 10개)", "10개", "10", "개"),
        ("볼트(두 세 개)", "세 개", "3", "개"),
        ("볼트 2, 3개", "3개", "3", "개"),
        ("볼트 10개쯤", "10개", "10", "개"),
    ],
)
def test_quantity_cut_out_of_a_longer_phrase_is_asked_again(said, cut, qty, uom):
    split = divided([goods("볼트", cut, qty=qty, uom=uom)])
    text = f"{said} 사고 설비 점검도 해 줘"
    results, _ = turn(["NEW_REQUEST", "OUT_OF_SCOPE"], text=text, split=split)
    assert (results[1].reason, results[1].artifacts) == ("SCOPE_RESTATE_REQUIRED", ())


@pytest.mark.parametrize(
    ("text", "quotes", "item", "excluded"),
    [
        ("필터 사고 필터 교체도 해 줘", ["필터"], "필터", "필터  교체"),
        ("모터 10개 사고 모터 설치도 해 줘", ["모터", "10개"], "모터", "모터 설치"),
        ("내일까지 볼트 사고 내일까지 점검해 줘", ["볼트", "내일까지"], "볼트", "내일까지 점검"),
    ],
)
def test_word_said_for_both_goods_and_service_does_not_block_consent(text, quotes, item, excluded):
    split = divided([goods(*quotes, item=item)], [excluded])
    results, _ = turn(["NEW_REQUEST", "OUT_OF_SCOPE"], text=text, split=split)
    assert results[1].reason == "SCOPE_CONSENT_REQUIRED"
    data = results[1].artifacts[0].data
    assert data["includedLines"][0]["rawText"] == " ".join(quotes)
    assert data["excludedServices"] == [" ".join(excluded.split())]


@pytest.mark.parametrize(
    "split",
    [
        divided(excluded=["설비 수리"]),
        divided([{**BOLT, "quotes": ["M10 볼트"]}]),
        divided([{**BOLT, "quotes": ["M8 볼트", " "]}]),
        divided([goods()]),
        divided([goods("장갑", item=" ")]),
        divided([goods("장갑", item="서보 모터")]),
        divided([goods("M8 볼트 1", qty="1")]),
        divided([goods("000개", item="개")]),
        divided(registered=["PR-0001 수량 변경"]),
        divided([goods("장갑 사고 설비 점검도", item="장갑")]),
        divided([goods("장갑 사고 설비", item="장갑")]),
        divided([goods("장갑", item="장갑")], ["장갑 사고 설비 점검"]),
        divided([], [], [" "]),
        divided(excluded=[]),
        divided(lines=[]),
        divided([], [], ["볼트는 다음 주까지"]),
        {"lines": "형식이 다른 답"},
    ],
    ids=[
        "하지 않은 용역",
        "바꾼 규격",
        "빈 인용",
        "인용 없음",
        "빈 품목명",
        "하지 않은 품목명",
        "뒤가 잘린 수량",
        "앞이 잘린 수량",
        "하지 않은 수정",
        "품목에 든 용역",
        "일부만 겹친 용역",
        "용역에 든 품목",
        "빈 수정",
        "뺄 일 없음",
        "품목 없음",
        "품목 없이 수정만",
        "형식 오류",
    ],
)
def test_untrusted_split_asks_the_requester_to_restate(split):
    results, seen = turn(["NEW_REQUEST", "OUT_OF_SCOPE"], text=MIXED, split=split)
    assert (results[1].status, results[1].reason) == ("DONE", "SCOPE_RESTATE_REQUIRED")
    assert "아직 처리하지 않았습니다" in results[1].answer and results[1].artifacts == ()
    assert [role for role, _, _ in seen] == [AGENTS["requester"].name]


@pytest.mark.parametrize("intents", [["DRAFT_UPDATE"], ["NEW_REQUEST", "DRAFT_UPDATE"]])
def test_consent_is_not_offered_while_changing_an_existing_draft(intents):
    results, seen = turn([*intents, "OUT_OF_SCOPE"], has_draft=True, text=MIXED, split=divided())
    assert [r.reason for r in results] == [None, "SCOPE_RESTATE_REQUIRED"] and len(seen) == 1


@pytest.mark.parametrize("intent", ["NEW_REQUEST", "DRAFT_UPDATE"])
def test_change_to_a_registered_request_does_not_block_intake(intent):
    lines = [goods("볼트 10개")] if intent == "NEW_REQUEST" else []
    split = divided(lines, [], ["PR-0001 수량 바꿔"])
    text = "볼트 10개 사고 PR-0001 수량 바꿔 줘"
    results, seen = turn([intent, "OUT_OF_SCOPE"], has_draft=True, text=text, split=split)
    assert [(r.reason, r.path) for r in results] == [
        (None, ("requester",)),
        (None, ("requester", "intake")),
    ]
    assert SHARES[intent] in seen[1][1] and SHARES["OUT_OF_SCOPE"] not in seen[1][1]
    # 나누는 데 쓴 모델 호출도 비용에 잡히도록 남긴다.
    assert [call.agent_id for call in results[1].calls] == ["requester", "intake"]


def test_failed_split_does_not_reach_intake():
    def fail(_):
        raise ValueError("synthetic prompt text")

    model = FixedChatModel(reply=lambda _: AIMessage("답변"))
    harness = ExecutionHarness(model, lookup_permissions=grant_test_tools)
    results = collect(
        run_turn(
            AgentGraph(harness),
            SCOPE,
            MIXED,
            ["NEW_REQUEST", "OUT_OF_SCOPE"],
            has_draft=False,
            splitter=splitter(FixedChatModel(reply=fail)),
        )
    )
    assert [(r.status, r.reason) for r in results] == [("DONE", None), ("FAILED", "MODEL_ERROR")]


@pytest.mark.parametrize("other", ["GENERAL", "OUT_OF_SCOPE"])
def test_draft_update_without_a_draft_is_asked_back_without_the_model(other):
    results, seen = turn(["DRAFT_UPDATE"])
    assert [(r.status, r.reason) for r in results] == [("DONE", "DRAFT_NOT_FOUND")]
    assert "작성 중인 초안이 없습니다" in results[0].answer and seen == []

    results, seen = turn(["DRAFT_UPDATE", other])
    assert [r.reason for r in results] == [None, "DRAFT_NOT_FOUND"] and len(seen) == 1


def test_draft_update_without_a_draft_joins_the_new_request():
    results, seen = turn(["NEW_REQUEST", "DRAFT_UPDATE"])
    assert [(r.reason, r.path) for r in results] == [(None, ("requester", "intake"))]
    assert len(seen) == 1

    _, seen = turn(["NEW_REQUEST", "DRAFT_UPDATE", "GENERAL"])
    assert "새로 사 달라는" in seen[-1][1] and "초안을 고치거나" in seen[-1][1]


def test_several_requests_in_a_mixed_message_stay_separate(tmp_path):
    def reply(messages):
        prompt, done = messages[0].text, [m for m in messages if m.type == "tool"]
        if "지난 요청과 대화" not in prompt or "검색 조건 없이" in prompt and done:
            return AIMessage("답변")
        searches = (
            [{}]
            if "검색 조건 없이" in prompt
            else [{"item_name": "너트"}, {"erp_pr_no": "PR-0001"}]
        )
        return call(searches[len(done)]) if len(done) < len(searches) else AIMessage("섞인 답")

    scope = SCOPE.model_copy(
        update={"actor_id": "local-requester", "purchase_request_id": "pr-demo"}
    )
    api = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite")))
    harness = ExecutionHarness(
        FixedChatModel(reply=reply),
        api.requester_tools(),
        lookup_permissions=FakePermissions(scope),
    )
    results = collect(
        run_turn(
            AgentGraph(harness),
            scope,
            "합성 문장",
            ["STATUS", "GENERAL"],
            has_draft=False,
            splitter=splitter(FixedChatModel(reply=lambda _: pytest.fail("나눌 말이 없음"))),
        )
    )
    assert [r.answer for r in results] == ["답변", "[PR-0003]\n답변", "[PR-0001]\n답변"]
