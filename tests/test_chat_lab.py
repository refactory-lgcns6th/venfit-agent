"""Only synthetic accounts on the loopback app, isolated databases per test."""

import asyncio
import json
from functools import partial

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from venfit_agent.harness.state import ToolError
from venfit_agent.main import app as product
from venfit_agent.requester import NOT_SAVED

from . import local_chat
from .fakes import lab, lab_store, metered
from .fakes.chat import FixedChatModel
from .fakes.http_tools import HttpTools
from .fakes.phoenix import Phoenix
from .fakes.tools.server import create_app

URL = "http://127.0.0.1:8010"
BUYER = {"X-Venfit-User": "P10031"}
REQUESTER = {"X-Venfit-User": "M12345"}
SESSIONS = "/api/sessions"


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("VENFIT_CHAT_DB", str(tmp_path / "chat.sqlite"))
    monkeypatch.delenv("VENFIT_LOCAL_PHOENIX", raising=False)
    monkeypatch.setattr(local_chat, "load_dotenv", lambda *_: pytest.fail("paid"))
    backend = HttpTools(transport=httpx.ASGITransport(app=create_app(tmp_path / "demo.sqlite")))
    monkeypatch.setattr(local_chat, "local_tools", lambda: backend)
    with TestClient(local_chat.app, base_url=URL, headers={"Origin": URL, **BUYER}) as client:
        yield client


def new(api):
    return SESSIONS + "/" + api.post(SESSIONS).json()["id"]


def post(api, path, **body):
    url, _ = path.rsplit("/", 1)
    return api.post(path, json={"revision": api.get(url).json()["revision"], **body})


def ask(api, url, text):
    response = post(api, url + "/messages", text=text)
    assert response.status_code == 200
    events = [json.loads(line) for line in response.iter_lines()]
    assert events[-1] == {"type": "done"}
    assert not any(e["type"] == "error" for e in events)
    return events


def test_local_only_and_account_isolation(api):
    assert TestClient(product).get("/api/users").status_code == 404
    assert api.get("/api/users").json()[0]["role"] == "requester"
    assert api.post(SESSIONS, headers={"Origin": "https://elsewhere.test"}).status_code == 403
    assert api.get(SESSIONS, headers={"X-Venfit-User": "unknown"}).status_code == 401
    url = new(api)
    assert api.get(url, headers=REQUESTER).status_code == 404
    assert api.get(SESSIONS, headers=REQUESTER).json() == []
    assert (
        api.post(
            url + "/messages", headers=REQUESTER, json={"revision": 0, "text": "안녕하세요"}
        ).status_code
        == 404
    )
    assert post(api, url + "/messages", text="질문", mode="anthropic").status_code == 400
    assert post(api, url + "/reset").status_code == 409
    assert post(api, url + "/sample").status_code == 409


def test_live_briefing_and_trace(api, monkeypatch):
    monkeypatch.setattr(local_chat, "collect_content", lambda: pytest.fail("Phoenix is off"))
    url = new(api)
    events = ask(api, url, "오늘 할 일 보여줘")
    progress = [e for e in events if e["type"] == "progress" and e["kind"] == "tool"]
    assert [(e["name"], e["state"]) for e in progress] == [("T-06", "start"), ("T-06", "end")]
    assert all("회신" not in str(e) for e in progress)
    msg = api.get(url).json()["messages"][-1]
    assert msg["lab"]["partial"] and msg["lab"]["inputTokens"] is None
    assert "회신 1건" in msg["text"] and "승인" in msg["text"]
    assert msg["lab"]["phoenix"] == "disabled"
    assert events.index(progress[0]) < events.index({"type": "message", "message": msg})
    assert not any(e.get("kind") == "tool" for e in ask(api, url, "안녕하세요"))


def test_partial_briefing_stays_visible_when_the_summary_fails(api, monkeypatch):
    original = local_chat.mock_reply

    def fail_summary(messages, **kwargs):
        if isinstance(messages[-1], local_chat.ToolMessage):
            raise TimeoutError
        return original(messages, **kwargs)

    monkeypatch.setattr(local_chat, "mock_reply", fail_summary)
    url = new(api)
    ask(api, url, "오늘 할 일 보여줘")
    msg = api.get(url).json()["messages"][-1]
    assert msg["lab"]["reason"] == "MODEL_ERROR" and msg["lab"]["partial"]
    assert "회신 1건" in msg["text"] and "승인" in msg["text"]


def test_reference_survives_reopen_and_uses_original_order(api):
    url = new(api)
    ask(api, url, "10번 품목 기록 보여줘")
    assert "밸브" in api.get(url).json()["messages"][-1]["text"]
    ask(api, url, "그 품목의 업체 추천해줘")
    session = api.get(url).json()
    card = session["messages"][-1]["cards"][0]
    second = card["rows"][1]["name"]
    assert card["rows"][1]["code"] == "vendor-2"
    other = new(api)
    ask(api, other, "그중 두 번째 업체는 어때?")
    assert second not in api.get(other).text
    assert api.get(url).json() == session
    ask(api, url, "그중 두 번째 업체는 어때?")
    msg = api.get(url).json()["messages"][-1]
    assert second in msg["text"] and card["rows"][0]["name"] not in msg["text"]
    assert msg["lab"]["calls"][1]["name"] == "T-28"
    ask(api, url, "그 업체는 어때?")
    assert second in api.get(url).json()["messages"][-1]["text"]
    paths = []
    request = local_chat.local_tools().request

    async def spy(method, path, **kwargs):
        paths.append(path)
        return await request(method, path, **kwargs)

    local_chat.local_tools().request = spy
    ask(api, url, "그 업체의 인증은?")
    assert "/vendors/vendor-2/meta" in paths
    assert second in api.get(url).json()["messages"][-1]["text"]
    ask(api, url, "20번 품목 기록은?")
    assert "밸브" not in api.get(url).json()["messages"][-1]["text"]


def test_named_and_implicit_vendor_followups_use_the_selected_supplier(api, monkeypatch):
    url = new(api)
    ask(api, url, "10번 품목 저장된 추천")
    ask(api, url, "그중 두 번째 업체는 어때?")
    backend = local_chat.local_tools()
    paths = []
    request = backend.request

    async def spy(method, path, **kwargs):
        paths.append(path)
        return await request(method, path, **kwargs)

    monkeypatch.setattr(backend, "request", spy)
    for query, expected in (
        ("거래 실적은?", "/erp/suppliers/0000000002/transactions"),
        ("가온정밀의 인증은?", "/vendors/vendor-1/meta"),
        ("나래기공 거래 실적은?", "/erp/suppliers/0000000002/transactions"),
        ("나래기공 업체 인증은?", "/vendors/vendor-2/meta"),
        ("나래기공 견적 검토용 거래 실적은?", "/erp/suppliers/0000000002/transactions"),
        ("나래기공 견적 확인 전에 업체 인증은?", "/vendors/vendor-2/meta"),
        ("나래기공 인증이 뭐야?", "/vendors/vendor-2/meta"),
        ("그 업체 인증이 뭐야?", "/vendors/vendor-2/meta"),
        ("나래기공의 거래 실적이 무엇인가요?", "/erp/suppliers/0000000002/transactions"),
    ):
        paths.clear()
        ask(api, url, query)
        assert paths[-1:] == [expected]


def test_definition_or_unresolved_vendor_does_not_reuse_the_last_vendor(api):
    url = new(api)
    ask(api, url, "10번 품목 저장된 추천")
    ask(api, url, "그중 두 번째 업체는 어때?")
    for question in (
        "ISO 인증이 뭐야?",
        "인증이 무슨 뜻이야?",
        "거래 실적이란 무엇인가요?",
        "다른 업체의 거래 실적은?",
    ):
        events = ask(api, url, question)
        assert not any(e.get("kind") == "tool" for e in events), question
    assert api.get(url).json()["messages"][-1]["mascot"] == "needs-review"


@pytest.mark.parametrize(
    ("question", "tool"),
    [("PR-0001 10번 품목 상태", "T-05"), ("ITEM-001 10행 기록", "T-26")],
)
def test_item_or_pr_code_and_line_number_remain_separate(api, question, tool):
    events = ask(api, new(api), question)
    assert [e["name"] for e in events if e.get("kind") == "tool" and e["state"] == "end"] == [tool]


@pytest.mark.parametrize(
    "query",
    [
        "첫 번째 업체 나래기공 인증",
        "가온정밀과 나래기공 거래 실적",
        "다온이엔지 거래 실적",
        "볼트 기록",
        "PR-0002 상태는?",
        "PR-0002 추천해줘",
        "ITEM-002의 거래 실적은?",
        "PR-0001과 PR-0002 비교",
        "line-20의 상태는?",
    ],
)
def test_conflicting_or_out_of_scope_followups_do_not_query_the_default(api, query):
    url = new(api)
    ask(api, url, "10번 품목 저장된 추천")
    assert not any(e.get("kind") == "tool" for e in ask(api, url, query))
    assert api.get(url).json()["messages"][-1]["mascot"] == "needs-review"


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("10번 품목의 견적 요청 기록 보여줘", "T-26"),
        ("10번 품목 견적 요청 상태 보여줘", "T-05"),
        ("10번 품목 지난 협상 기록 보여줘", "T-26"),
    ],
)
def test_completed_lookup_is_not_replaced_by_sample_instructions(api, text, name):
    url = new(api)
    ask(api, url, text)
    session = api.get(url).json()
    last = session["messages"][-1]
    assert last["lab"]["calls"][1]["name"] == name
    assert "밸브" in last["text"] and not session["canSample"]


def test_requester_status_chip_cannot_start_a_new_purchase(api):
    api.headers.update(REQUESTER)
    url = new(api)
    ask(api, url, "내 구매 요청 상태 조회")
    assert not api.get(url).json()["canSample"]
    assert post(api, url + "/sample").status_code == 409


def said(api, url, text):
    ask(api, url, text)
    return api.get(url).json()["messages"][-1]


def test_requester_picks_one_of_several_requests_with_a_button(api):
    api.headers.update(REQUESTER)
    url = new(api)
    msg = said(api, url, "모터 건 상태 알려줘")
    assert msg["lab"]["reason"] == "TARGET_CHOICE" and msg["lab"]["allowedTools"] == [
        "T-05",
        "T-23",
    ]
    first, *others = msg["next"]["actions"]
    assert others and all(action.split()[0] in msg["text"] for action in msg["next"]["actions"])
    picked = said(api, url, first)
    assert picked["text"].startswith(f"[{first.split()[0]}]\n") and "모터 · " in picked["text"]
    assert "next" not in picked


def test_requester_agrees_to_leave_services_out_with_a_button(api):
    api.headers.update(REQUESTER)
    url = new(api)
    msg = said(api, url, "볼트 10개 구매 요청하고 설치도 해줘")
    assert msg["lab"]["reason"] == "SCOPE_CONSENT_REQUIRED"
    assert "- 설치도 해줘" in msg["text"] and not api.get(url).json()["canSample"]
    assert msg["next"]["actions"] == ["볼트 10개 구매 요청"]
    agreed = said(api, url, "볼트 10개 구매 요청")
    assert agreed["lab"]["roles"][-1] == "요청 접수 에이전트" and NOT_SAVED in agreed["text"]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("볼트 구매 요청하고 설치도 해줘", "SCOPE_RESTATE_REQUIRED"),
        ("초안 보완해줘", "DRAFT_NOT_FOUND"),
    ],
)
def test_guidance_does_not_offer_a_sample(api, text, reason):
    api.headers.update(REQUESTER)
    url = new(api)
    msg = said(api, url, text)
    assert (msg["lab"]["status"], msg["lab"]["reason"]) == ("DONE", reason)
    assert not api.get(url).json()["canSample"] and "샘플" not in msg["text"]


def test_one_failed_part_marks_the_turn_but_keeps_the_other_answer(api, monkeypatch):
    original = local_chat.mock_reply

    def fail_intake(messages, **kwargs):
        if messages[0].text.startswith("요청 접수"):
            raise TimeoutError
        return original(messages, **kwargs)

    monkeypatch.setattr(local_chat, "mock_reply", fail_intake)
    api.headers.update(REQUESTER)
    url = new(api)
    msg = said(api, url, "PR-0003 상태 알려주고 볼트 10개 구매 요청")
    assert (msg["lab"]["status"], msg["lab"]["reason"]) == ("FAILED", "MODEL_ERROR")
    assert msg["mascot"] == "error" and not api.get(url).json()["canSample"]
    assert msg["text"].startswith("[PR-0003]\n너트") and "요청 처리에 실패했습니다" in msg["text"]


def test_requester_mixed_questions_are_answered_in_order(api):
    api.headers.update(REQUESTER)
    msg = said(api, new(api), "PR-0003 상태 알려주고 육각볼트 10개 구매 요청")
    assert msg["lab"]["intent"] == "STATUS, NEW_REQUEST"
    assert msg["text"].startswith("[PR-0003]\n너트") and msg["text"].endswith(NOT_SAVED)
    spans = [row["span_id"] for row in msg["lab"]["calls"] + msg["lab"]["steps"]]
    assert len(spans) == len(set(spans))


def test_requester_live_turn_sends_only_the_current_text(api, monkeypatch):
    seen = []

    def respond(messages):
        seen.append(" ".join(m.text for m in messages))
        return AIMessage(content='{"intents": ["GENERAL"]}')

    monkeypatch.setattr(local_chat, "load_dotenv", lambda *_: None)
    monkeypatch.setattr(local_chat, "local_anthropic_model", lambda: FixedChatModel(reply=respond))
    monkeypatch.setattr(local_chat, "metered", lambda model, _: model)
    api.headers.update(REQUESTER)
    url = new(api)
    ask(api, url, "앞선 합성 질문")
    live = post(api, url + "/messages", text="후속 질문", mode="anthropic", confirmed=True)
    assert live.is_success and len(seen) == 2
    assert all("후속 질문" in text and "앞선" not in text for text in seen)


def test_r01_sends_the_choice_event_locally(api):
    body = {"taskRunId": "run", "conversationId": "c", "turnId": "t", "channel": "REQUESTER"}
    body |= {"text": "모터 건 상태", "purchaseRequestId": "pr-demo", "draftVersionNo": 1}
    auth = {"Authorization": "Bearer local-mock"}
    response = api.post("/agent/v1/chat", headers=auth, json=body)
    assert "event: target.choice\n" in response.text and "PR-0017" in response.text


def test_fork_is_opt_in_and_reset_rejects_late_result(api):
    url = new(api)
    ask(api, url, "견적 메일 보내줘")
    assert not api.get(url).json()["canSample"]
    ask(api, url, "견적 요청 준비해줘")
    original = api.get(url).json()
    assert original["canSample"] and not original["sample"]
    sample = post(api, url + "/sample").json()
    other = post(api, url + "/sample").json()
    assert sample["sample"] and sample["id"] != other["id"]
    path = SESSIONS + "/" + sample["id"]
    ask(api, path, "현재 진행 상황")
    rev = api.get(path).json()["revision"]
    reset = post(api, path + "/reset").json()
    assert reset["messages"] == sample["messages"] and reset["revision"] > rev
    assert (
        api.post(path + "/messages", json={"text": "늦은 입력", "revision": rev}).status_code == 409
    )
    assert api.get(url).json() == original and api.get(SESSIONS + "/" + other["id"]).json() == other


def test_saved_trace_records_blocked_and_failed_steps(api):
    url = new(api)
    ask(api, url, "견적 메일 보내줘")
    assert api.get(url).json()["messages"][-1]["trace"][-1]["state"] == "blocked"
    local_chat.local_tools().scenario = "unavailable"
    ask(api, url, "오늘 할 일 보여줘")
    trace = api.get(url).json()["messages"][-1]["trace"]
    assert [step["state"] for step in trace] == ["end", "error"]


def test_error_and_revocation_do_not_enable_samples(api, monkeypatch):
    url = new(api)
    for scenario in ("revoked", "unavailable"):
        local_chat.local_tools().scenario = scenario
        ask(api, url, "오늘 할 일 보여줘")
        session = api.get(url).json()
        assert not session["canSample"]
        last = session["messages"][-1]
        assert last["lab"]["status"] != "DONE" and not last["cards"]
        assert "회신 1건" not in last["text"]


def test_live_tool_starts_before_response(api, monkeypatch):
    async def test():
        url = new(api)
        session = lab_store.get(lab_store.USERS[1], url.split("/")[-1])
        release = asyncio.Event()
        request = local_chat.local_tools().request

        async def slow(method, path, **kwargs):
            if path == "/briefing":
                await release.wait()
            return await request(method, path, **kwargs)

        monkeypatch.setattr(local_chat.local_tools(), "request", slow)
        stream = lab.answer(
            session, lab.Send(revision=0, text="오늘 할 일"), local_chat.run_session, True
        )
        async with asyncio.timeout(4):
            async for data in stream:
                e = json.loads(data)
                if e.get("name") == "T-06" and e["state"] == "start":
                    assert not api.get(url).json()["messages"]
                    release.set()
                    break
            assert release.is_set()
            assert [json.loads(line) async for line in stream][-1] == {"type": "done"}

    asyncio.run(test())


def test_sample_restores_mail_per_vendor_and_rejects_duplicates(api, monkeypatch):
    original = new(api)
    ask(api, original, "견적 요청 준비해줘")
    fork = post(api, original + "/sample").json()
    url = SESSIONS + "/" + fork["id"]

    def forbidden():
        pytest.fail("sample used tools")

    monkeypatch.setattr(local_chat, "local_tools", forbidden)
    card = fork["messages"][-1]["cards"][0]

    def click(c, action, **payload):
        return post(api, url + "/act", cardId=c["id"], action=action, payload=payload)

    assert click(card, "rfq", selected=["vendor-1", "vendor-2"]).is_success
    for mail in api.get(url).json()["messages"][-1]["cards"]:
        assert click(mail, "approve", version=mail["version"]).is_success
        assert click(mail, "approve", version=mail["version"]).status_code == 409
    saved = api.get(url).json()
    assert len(saved["targets"]) == 2 and all("reply" not in t for t in saved["targets"])
    raw = "  합성 견적입니다.\n  보내주신 도면 확인했습니다.  "
    body = dict(targetId=saved["targets"][0]["id"], subject="예시", body=raw)
    assert post(api, url + "/reply", **body).is_success
    assert post(api, url + "/reply", **body).status_code == 409
    with TestClient(local_chat.app, base_url=URL, headers={"Origin": URL, **BUYER}) as again:
        saved = again.get(url).json()
        assert saved["targets"][0]["reply"]["body"] == raw and "reply" not in saved["targets"][1]
        assert "대기 1건" in again.get("/api/home").json()["items"][0]["sub"]
        ask(again, url, "회신 상황 알려줘")
        assert "대기 1건" in again.get(url).json()["messages"][-1]["text"]
    assert not api.get(original).json()["targets"]
    assert api.get(url).json()["canSample"]
    branch = post(api, url + "/sample").json()
    assert not branch["canSample"] and branch["id"] != fork["id"]
    assert branch["targets"][0]["reply"]["body"] == raw
    assert branch["targets"][0]["sampleQuote"]["unitPrice"] == 10000
    assert "sampleQuote" not in api.get(url).json()["targets"][0]
    nested = SESSIONS + "/" + branch["id"]
    assert post(
        api,
        nested + "/reply",
        targetId=branch["targets"][1]["id"],
        subject="직접 작성",
        body="합성 회신",
    ).is_success
    restored = post(api, nested + "/reset").json()
    assert restored["targets"] == branch["targets"]
    assert restored["messages"] == branch["messages"]
    assert "reply" not in restored["targets"][1]
    assert post(api, url + "/reset").json()["targets"] == []


def rfq_sample(api):
    url = new(api)
    ask(api, url, "견적 요청 준비해줘")
    fork = post(api, url + "/sample").json()
    return SESSIONS + "/" + fork["id"], fork["messages"][-1]["cards"][0]["id"]


def select(api, url, card, *codes, **fields):
    payload = {"selected": codes}
    return post(api, url + "/act", cardId=card, action="rfq", payload=payload, **fields)


def last_mails(api, url):
    message = api.get(url).json()["messages"][-1]
    return {c["code"]: c for c in message["cards"]}, message["text"]


def test_rfq_button_writes_the_sample_values_into_each_draft(api):
    url, card = rfq_sample(api)
    assert select(api, url, card, "vendor-1", "vendor-2").is_success
    mails, _ = last_mails(api, url)
    assert list(mails) == ["vendor-1", "vendor-2"]
    for code, name in (("vendor-1", "가온정밀"), ("vendor-2", "나래기공")):
        assert mails[code]["subject"] == "밸브 견적 요청드립니다"
        assert name in mails[code]["body"]
        for row in (
            "- 품목: 밸브",
            "- 품목코드: ITEM-001",
            "SUS304 DN25",
            "- 수량: 10 EA",
            "- 희망 입고일: 2027-01-25",
            "- 회신 기한: 2027-01-08 18:00 (한국 시간)",
        ):
            assert row in mails[code]["body"]


def test_failed_draft_keeps_the_others_and_can_be_written_again(api, monkeypatch):
    url, card = rfq_sample(api)
    good = local_chat.mock_mail

    def broken(messages):
        return AIMessage(content="{}") if "나래기공" in messages[-1].text else good(messages)

    monkeypatch.setattr(local_chat, "mock_mail", broken)
    assert select(api, url, card, "vendor-1", "vendor-2").is_success
    mails, text = last_mails(api, url)
    assert list(mails) == ["vendor-1"] and "나래기공" in text
    monkeypatch.setattr(local_chat, "mock_mail", good)
    assert select(api, url, card, "vendor-1", "vendor-2").is_success
    assert list(last_mails(api, url)[0]) == ["vendor-2"]


def test_refused_or_repeated_selection_never_reaches_the_model(api, monkeypatch):
    url, card = rfq_sample(api)
    monkeypatch.setattr(local_chat, "mock_mail", lambda _: pytest.fail("model"))
    monkeypatch.setattr(local_chat, "paid_model", lambda: pytest.fail("paid"))
    assert select(api, url, card, "missing").status_code == 409
    assert select(api, url, card, "vendor-1", mode="anthropic").status_code == 400
    calls = []

    async def draft(session, vendors, mode):
        calls.append(list(vendors))
        await asyncio.sleep(0.05)
        return dict.fromkeys(vendors, "MODEL_ERROR")

    monkeypatch.setattr(local_chat, "draft_rfq", draft)
    body = dict(revision=0, cardId=card, action="rfq", payload={"selected": ["vendor-1"]})

    async def twice():
        transport = httpx.ASGITransport(app=local_chat.app)
        async with httpx.AsyncClient(
            transport=transport, base_url=URL, headers={"Origin": URL, **BUYER}
        ) as client:
            return await asyncio.gather(*(client.post(url + "/act", json=body) for _ in "12"))

    assert sorted(r.status_code for r in asyncio.run(twice())) == [200, 409]
    assert calls == [["vendor-1"]]


def test_stopping_cancels_the_model_and_keeps_the_saved_chat(api, monkeypatch):
    url, card = rfq_sample(api)
    states = []
    body = dict(revision=0, cardId=card, action="rfq", payload={"selected": ["vendor-1"]})

    async def stop():
        started = asyncio.Event()

        async def draft(*args):
            started.set()
            try:
                await asyncio.sleep(5)
                states.append("finished")
            except asyncio.CancelledError:
                states.append("cancelled")
                raise

        monkeypatch.setattr(local_chat, "draft_rfq", draft)
        incoming = [{"type": "http.request", "body": json.dumps(body).encode()}]

        async def receive():
            if incoming:
                return incoming.pop()
            await started.wait()
            return {"type": "http.disconnect"}

        async def send(_):
            pass

        headers = {"Host": URL[7:], "Origin": URL, "Content-Type": "application/json", **BUYER}
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": url + "/act",
            "query_string": b"",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        }
        await local_chat.app(scope, receive, send)

    original = local_chat.draft_rfq
    asyncio.run(stop())
    monkeypatch.setattr(local_chat, "draft_rfq", original)
    assert states == ["cancelled"] and api.get(url).json()["revision"] == 0
    assert select(api, url, card, "vendor-1").is_success
    assert len(last_mails(api, url)[0]) == 1


def test_confirmed_paid_draft_sends_only_the_item_and_the_vendor(api, monkeypatch, tmp_path):
    url, card = rfq_sample(api)
    seen = []

    def respond(messages):
        seen.append(json.loads(messages[-1].text))
        return local_chat.mock_mail(messages)

    paid(monkeypatch, tmp_path, respond, calls=2)
    fields = dict(mode="anthropic", confirmed=True)
    assert select(api, url, card, "vendor-1", "vendor-2", **fields).is_success
    assert len(last_mails(api, url)[0]) == 2
    assert sorted(seen, key=str) == [
        {"품목명": "밸브", "업체 이름": name} for name in ("가온정밀", "나래기공")
    ]


def negotiation_sample(api):
    """A sample where vendor-1 has replied. Returns the card that offers the negotiation."""
    url, card = rfq_sample(api)
    assert select(api, url, card, "vendor-1").is_success
    mail = last_mails(api, url)[0]["vendor-1"]
    act = partial(post, api, url + "/act")
    assert act(cardId=mail["id"], action="approve", payload={"version": 1}).is_success
    target = api.get(url).json()["targets"][0]["id"]
    assert post(api, url + "/reply", targetId=target, subject="회신", body="합성").is_success
    ready = api.get(url).json()["messages"][-1]["cards"][0]
    assert act(cardId=ready["id"], action="compare").is_success
    return url, api.get(url).json()["messages"][-1]["cards"][-1]["id"]


@pytest.mark.parametrize(("action", "asks_amount"), [("negotiate", True), ("delivery", False)])
def test_negotiation_button_writes_the_synthetic_target(
    api, monkeypatch, tmp_path, action, asks_amount
):
    url, card = negotiation_sample(api)
    seen = []

    def respond(messages):
        seen.append(json.loads(messages[-1].text))
        return local_chat.mock_negotiation(messages)

    paid(monkeypatch, tmp_path, respond, calls=1)
    click = partial(post, api, url + "/act", cardId=card, action=f"{action}-vendor-1")
    assert click(mode="anthropic").status_code == 400
    assert click(mode="anthropic", confirmed=True).is_success
    mail = last_mails(api, url)[0]["vendor-1"]
    assert mail["kind"] == "negotiation" and mail["status"] == "draft"
    assert "- 희망 납기: 2027-01-25" in mail["body"]
    assert ("- 희망 금액: 85,000원" in mail["body"]) is asks_amount
    assert ("원" in mail["body"]) is asks_amount
    assert seen == [{"품목명": "밸브", "업체 이름": "가온정밀"}]


def test_failed_negotiation_mail_can_be_written_again(api, monkeypatch):
    url, card = negotiation_sample(api)
    click = partial(post, api, url + "/act", cardId=card, action="negotiate-vendor-1")
    good = local_chat.mock_negotiation
    monkeypatch.setattr(local_chat, "mock_negotiation", lambda _: AIMessage(content="{}"))
    assert click().is_success
    mails, text = last_mails(api, url)
    assert not mails and "가온정밀" in text
    monkeypatch.setattr(local_chat, "mock_negotiation", good)
    assert click().is_success
    assert list(last_mails(api, url)[0]) == ["vendor-1"]


def test_access_revoked_on_restoration_and_late_answer_cannot_undo_reset(api, monkeypatch):
    url = new(api)
    ask(api, url, "견적 요청 준비해줘")
    fork = post(api, url + "/sample").json()
    sample = SESSIONS + "/" + fork["id"]
    stale = lab_store.get(lab_store.USERS[1], fork["id"])
    assert post(api, sample + "/reset").is_success
    stale["messages"].append({"text": "obsolete"})
    with pytest.raises(lab.HTTPException) as conflict:
        lab_store.save(stale)
    assert conflict.value.status_code == 409
    assert "obsolete" not in api.get(sample).text
    monkeypatch.setattr(lab_store, "permitted", lambda user, line: not line)
    assert api.get(sample).status_code == 403
    assert fork["id"] not in api.get(SESSIONS).text
    assert api.post(sample + "/reset", json={"revision": 1}).status_code == 403
    assert post(api, url + "/sample").status_code == 403


def test_requester_approval_only_from_card(api):
    api.headers.update(REQUESTER)
    url = new(api)
    ask(api, url, "볼트 10개 구매 요청")
    fork = post(api, url + "/sample").json()
    sample = SESSIONS + "/" + fork["id"]
    card = fork["messages"][-1]["cards"][0]
    ask(api, sample, "승인해줘")
    assert not api.get(sample).json()["work"]
    assert post(api, sample + "/act", cardId=card["id"], action="register").is_success
    assert len(api.get(sample).json()["work"]) == 1
    assert post(api, sample + "/act", cardId=card["id"], action="register").status_code == 409
    assert not api.get(url).json()["work"]


def test_offline_request_cannot_turn_denial_into_sample(api, monkeypatch):
    monkeypatch.setattr(local_chat, "local_tools", lambda: None)
    url = new(api)
    ask(api, url, "10번 품목 저장된 추천 업체한테 메일 보내줘")
    s = api.get(url).json()
    assert not s["canSample"] and s["messages"][-1]["lab"]["status"] == "STOPPED"
    ask(api, url, "10번 품목 저장된 추천")
    assert api.get(url).json()["canSample"]


def test_saved_line_stays_protected_after_invalid_reference(api, monkeypatch):
    url = new(api)
    ask(api, url, "10번 품목 기록")
    ask(api, url, "20번 품목 상태")
    monkeypatch.setattr(lab_store, "permitted", lambda user, line: not line)
    assert api.get(url).status_code == 403


def test_close_before_stream_does_not_lock_chat(api, monkeypatch):
    from starlette.responses import StreamingResponse

    url = new(api)

    async def disconnected(*args):
        raise OSError("test disconnect")

    with monkeypatch.context() as patch:
        patch.setattr(StreamingResponse, "__call__", disconnected)
        with pytest.raises(OSError):
            post(api, url + "/messages", text="오늘 할 일")
    ask(api, url, "오늘 할 일")


def test_metadata_has_one_live_reservation(api):
    url = new(api)
    events = ask(api, url, "10번 품목 업체 추천해줘")
    assert [e["state"] for e in events if e.get("name") == "T-10"] == ["start", "end"]


COLLECT = "10번 품목 업체 근거 수집해줘"


def test_collects_web_evidence_with_the_product_function(api):
    url = new(api)
    events = ask(api, url, COLLECT)
    assert "웹 페이지 읽기 중" in {e.get("text") for e in events}
    [_, reply] = api.get(url).json()["messages"]
    source = "    출처: https://vendor-1.example.invalid/products/vv-100"
    assert reply["text"].splitlines() == [
        "근거 수집 1회째입니다. 남은 횟수는 2회입니다.",
        "• 가온정밀 볼 밸브 VV-100",
        "  재질: SUS304",
        "  최고 사용 압력: 1.0 MPa",
        source,
        "  공급 형태: 제조",
        source,
        "  소재: SUS304",
        source,
        "  적용 분야: 식품, 공조",
        source,
        "• 나래기공 볼 밸브 NV-20",
        "  규격 미확인: 찾은 값 없음",
        # The vendor's page calls it a maker, but not of this product.
        "  공급 형태 미확인: 찾은 값 없음",
        "  소재 미확인: 찾은 값 없음",
        "  적용 분야 미확인: 찾은 값 없음",
    ]
    log = reply["lab"]
    assert (log["intent"], log["status"]) == ("COLLECT", "DONE")
    names = [call["name"] for call in log["calls"]]
    assert names.count("T-10") == 1 and names.count("T-30") == 8
    pages = [call for call in log["calls"] if call["name"] == "T-12"]
    assert len(pages) == 4
    assert {call["agent_id"] for call in log["calls"] if call["name"] == "T-30"} == {"metadata"}

    # What was found is not researched again, and each new call uses up a reservation.
    ask(api, url, COLLECT)
    again = api.get(url).json()["messages"][-1]["text"]
    assert "2회째" in again and "가온정밀" not in again and "나래기공" in again
    ask(api, url, COLLECT)
    ask(api, url, COLLECT)
    assert "소재 미확인: 조사 한도 도달" in api.get(url).json()["messages"][-1]["text"]


def test_failed_collection_shows_the_code(api):
    url = new(api)
    backend = local_chat.local_tools()
    request = backend.request

    async def refuse(method, path, *args, **kwargs):
        if path == "/metadata/collect":
            raise ToolError(403, "FORBIDDEN")
        return await request(method, path, *args, **kwargs)

    backend.request = refuse
    ask(api, url, COLLECT)
    log = last_run(api, url)
    assert (log["status"], log["reason"]) == ("FAILED", "FORBIDDEN")


def paid(monkeypatch, tmp_path, respond, calls):
    monkeypatch.setattr(local_chat, "load_dotenv", lambda *_: None)
    monkeypatch.setattr(local_chat, "local_anthropic_model", lambda: FixedChatModel(reply=respond))
    monkeypatch.setattr(metered, "LEDGER", tmp_path / "paid.sqlite")
    monkeypatch.setenv("LLM_MODEL_DEFAULT", "fake")
    for name, value in {
        "MAX_CALLS": str(calls),
        "MAX_TOKENS": "100000",
        "MAX_USD": "1",
        "INPUT_USD_PER_M": "1",
        "OUTPUT_USD_PER_M": "5",
    }.items():
        monkeypatch.setenv("VENFIT_" + name, value)


def test_only_confirmed_turn_passes_its_own_history_to_metered_model(
    api, exported, monkeypatch, tmp_path
):
    first = new(api)
    ask(api, first, "앞선 합성 질문")
    other = new(api)
    ask(api, other, "별개 대화")
    seen = []

    def respond(messages):
        seen.append([(m.type, m.text) for m in messages])
        return AIMessage(
            content="합성 답변",
            usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
        )

    paid(monkeypatch, tmp_path, respond, calls=1)
    r = post(api, first + "/messages", text="후속 질문", mode="anthropic", confirmed=True)
    assert r.is_success and len(seen) == 1
    assert [text for kind, text in seen[0] if kind == "human"] == ["앞선 합성 질문", "후속 질문"]
    assert any(kind == "ai" for kind, text in seen[0]) and "별개 대화" not in str(seen)
    result = api.get(first).json()["messages"][-1]
    assert result["lab"]["inputTokens"] == 5 and result["lab"]["outputTokens"] == 2
    [call] = result["lab"]["calls"]
    assert call["model_id"] == "fake"
    assert call["cost_usd"] == result["lab"]["costUsd"] == pytest.approx(0.000015)
    root, _, model = decoded(exported[-1])
    assert root["metadata"]["costUsd"] == call["cost_usd"] and "cost" not in str(model)
    sent = [(m["role"], m["content"]) for m in model["input.value"]]
    assert sent == seen[0]
    # Phoenix sums tokens over the trace, so only the model span reports them.
    assert model["llm.token_count.prompt"] == 5 and "llm.token_count.prompt" not in root
    assert post(api, first + "/messages", text="다음", mode="anthropic").status_code == 400
    assert len(seen) == 1


def decoded(request):
    """Unwrap JSON values too, because escaped Korean would hide content from a text search."""
    spans = []
    for span in request.resource_spans[0].scope_spans[0].spans:
        values = {}
        for a in span.attributes:
            kind = a.value.WhichOneof("value")
            values[a.key] = getattr(a.value, kind)
        for key in ("input", "output"):
            if values.get(key + ".mime_type") == "application/json":
                values[key + ".value"] = json.loads(values[key + ".value"])
        if "metadata" in values:
            values["metadata"] = json.loads(values["metadata"])
        spans.append(
            dict(
                id=span.span_id.hex(),
                trace=span.trace_id.hex(),
                parent=span.parent_span_id.hex(),
                name=span.name,
                ok=span.status.code == span.status.STATUS_CODE_OK,
                message=span.status.message,
                **values,
            )
        )
    return spans


@pytest.fixture
def exported(api, monkeypatch):
    requests = []

    def capture(req):
        requests.append(ExportTraceServiceRequest.FromString(req.content))
        return httpx.Response(200)

    px = Phoenix(transport=httpx.MockTransport(capture))
    monkeypatch.setattr(local_chat, "local_phoenix", lambda: px)
    return requests


def last_run(api, url):
    return api.get(url).json()["messages"][-1]["lab"]


def test_screen_and_phoenix_share_ids_parents_and_order(api, exported):
    url = new(api)
    ask(api, url, "10번 품목 업체 추천해줘")
    ask(api, url, "안녕하세요")
    assert len(exported) == 2
    spans, later = map(decoded, exported)
    root, *children = spans
    log = api.get(url).json()["messages"][1]["lab"]

    assert (root["name"], root["parent"]) == ("채팅 · LINE_TASK", "")
    assert {s["trace"] for s in spans} == {log["traceId"]} != {later[0]["trace"]}
    assert {s["session.id"] for s in (*spans, *later)} == {url.split("/")[-1]}
    assert root["input.value"] == "10번 품목 업체 추천해줘"
    assert root["output.value"] == api.get(url).json()["messages"][1]["text"].split("\n")[0]
    assert root["metadata"]["intent"] == log["intent"] == "LINE_TASK"
    assert root["metadata"]["allowedTools"] == log["allowedTools"] == []

    shown = [(s["span_id"], root["id"], s["label"]) for s in log["steps"]]
    shown += [(c["span_id"], c["parent_id"], c["label"]) for c in log["calls"]]
    assert [(s["id"], s["parent"], s["name"]) for s in children] == shown
    tree = [
        (step["label"], [c["label"] for c in log["calls"] if c["parent_id"] == step["span_id"]])
        for step in log["steps"]
    ]
    assert tree == [
        ("구매 담당자 오케스트레이터", ["모델"]),
        ("업체 추천 에이전트", ["모델", "T-10 업체 근거 수집 예약"]),
        ("메타데이터 에이전트", ["모델"]),
        ("업체 추천 에이전트", ["모델"]),
    ]
    assert all({"input.value", "output.value"} <= s.keys() for s in spans)
    agent = next(s for s in children if s["name"] == "업체 추천 에이전트")
    assert agent["output.value"] == {"delegate_to": "metadata"}
    model = next(s for s in children if s["parent"] == agent["id"])
    assert model["openinference.span.kind"] == "LLM" and model["llm.model_name"] == "fixed"
    assert [m["role"] for m in model["input.value"]] == ["system", "human"]
    reservation = next(s for s in children if s["name"].startswith("T-10"))
    assert reservation["output.value"]["targets"] == {"vendor-1": ["QUALITY_CERT"]}
    assert reservation["tool.name"] == "T-10"


def test_failed_and_blocked_runs_export_codes_without_credentials(api, exported):
    url = new(api)
    ask(api, url, "오늘 할 일 보여줘")
    done = last_run(api, url)
    local_chat.local_tools().scenario = "unavailable"
    ask(api, url, "오늘 할 일 보여줘")
    failed = last_run(api, url)
    ask(api, url, "견적 메일 보내줘")
    blocked = last_run(api, url)
    ok, error, stop = map(decoded, exported)

    assert done["allowedTools"] == ["T-06"] and done["calls"][1]["http_status"] is None
    lookup = next(s for s in ok if s["name"] == "T-06 오늘 할 일 조회")
    assert lookup["output.value"]["groups"] and all(s["ok"] and not s["message"] for s in ok)

    call = failed["calls"][-1]
    assert (call["status"], call["http_status"], call["error_code"]) == (
        "ERROR",
        503,
        "POLICY_UNAVAILABLE",
    )
    assert error[-1]["id"] == call["span_id"]
    assert error[-1]["message"] == "503 POLICY_UNAVAILABLE"
    assert error[-1]["output.value"] == {"status": 503, "code": "POLICY_UNAVAILABLE"}
    assert [(s["ok"], s["message"]) for s in error[:2]] == [(False, "TOOL_ERROR")] * 2
    assert not any("output.value" in s for s in error[:2])

    assert blocked["calls"][0]["status"] == "BLOCKED" and blocked["calls"][0]["http_status"] is None
    assert [s["message"] for s in stop] == ["TOOL_NOT_ALLOWED", "TOOL_NOT_ALLOWED", "BLOCKED"]
    assert not any("output.value" in s for s in stop)
    everything = str([ok, error, stop])
    assert "회신" in everything
    assert "local-only" not in everything and "Bearer" not in everything


def test_content_never_reaches_saved_chats_product_route_or_logs(
    api, exported, monkeypatch, caplog
):
    url = new(api)
    events = ask(api, url, "오늘 할 일 보여줘")
    log = json.dumps(last_run(api, url), ensure_ascii=False)
    assert "purchaseRequestId" not in log and "오늘 할 일 보여줘" not in log
    assert "벤핏 로컬 테스트다" not in str(events) + api.get(url).text + caplog.text

    monkeypatch.setattr(local_chat, "collect_content", lambda: pytest.fail("product route"))
    turn = dict(taskRunId="r", conversationId="c", turnId="t", channel="BUYER", text="오늘 할 일")
    headers = {"Authorization": "Bearer local-mock"}
    response = api.post("/agent/v1/chat", json=turn, headers=headers)
    assert response.is_success and len(exported) == 1
    assert "event: message.delta" in response.text
    assert "groups" not in response.text and "span" not in response.text


def test_external_phoenix_address_stops_before_running(api, monkeypatch):
    monkeypatch.setenv("VENFIT_LOCAL_PHOENIX", "http://phoenix.example.test:6006")
    monkeypatch.setattr(local_chat.ChatExecution, "run", lambda *_: pytest.fail("ran"))
    response = post(api, (url := new(api)) + "/messages", text="오늘 할 일")
    assert json.loads(response.text.splitlines()[-1])["type"] == "error"
    assert not api.get(url).json()["messages"]
