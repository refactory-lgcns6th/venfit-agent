import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from venfit_agent.harness.model import local_anthropic_model
from venfit_agent.main import app as service

from . import local_chat
from .fakes.backend import FakeReservations
from .fakes.chat import FixedChatModel

URL = "http://127.0.0.1:8010"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("TOOL_API_URL", raising=False)
    monkeypatch.setattr(local_chat, "reservations", FakeReservations())
    monkeypatch.setattr(local_chat, "load_dotenv", lambda *_: pytest.fail("read a real .env"))
    monkeypatch.setattr(local_chat, "local_anthropic_model", lambda: pytest.fail("live model"))
    with TestClient(local_chat.app, base_url=URL, headers={"Origin": URL}) as client:
        yield client


def test_only_local_app_serves_chat(client):
    page = client.get("/")
    if (local_chat.DIST / "index.html").is_file():
        assert page.status_code == 200 and 'id="root"' in page.text
        assert client.get("/brand/logo/venfit-favicon-32.svg").is_success
    else:
        assert page.status_code == 503 and "npm run build" in page.text
    with TestClient(service) as product:
        assert product.get("/").status_code == 404
        assert product.post("/chat").status_code == 404


def test_briefing_uses_real_harness_with_one_fake_read(client):
    response = client.post("/chat", json={"text": "오늘 할 일 보여줘"})
    assert response.status_code == 200
    turn = response.json()
    assert turn["status"] == "DONE"
    assert "회신 1건" in turn["answer"] and "승인" in turn["answer"]
    assert [c["name"] for c in turn["calls"]] == ["model", "T-06", "model"]
    assert turn["artifacts"][0]["data"]["meta"]["partial"] is True
    assert "scope" not in turn


def test_line_history_and_blocked_write_are_separate_runs(client):
    history = client.post("/chat", json={"text": "10번 품목 기록 보여줘"}).json()
    assert "기록 없음" in history["answer"] and history["calls"][1]["name"] == "T-26"
    blocked = client.post("/chat", json={"text": "견적 메일 보내줘"}).json()
    assert blocked["status"] == "STOPPED" and blocked["reason"] == "TOOL_NOT_ALLOWED"
    assert not blocked["artifacts"]
    assert [c["status"] for c in blocked["calls"]] == ["BLOCKED"]


def test_mock_explains_unsupported_requests_without_tools(client):
    turn = client.post("/chat", json={"text": "다른 주제"}).json()
    assert "모의" in turn["answer"]
    assert [c["name"] for c in turn["calls"]] == ["model"]


@pytest.mark.parametrize(
    ("channel", "text", "path"),
    [
        ("REQUESTER", "볼트 10개 구매 요청", ["requester", "intake"]),
        ("BUYER", "10번 품목 견적 비교해줘", ["buyer", "quotation"]),
        ("BUYER", "10번 품목 협상 도와줘", ["buyer", "negotiation"]),
        (
            "BUYER",
            "10번 품목 업체 추천해줘",
            ["buyer", "recommendation", "metadata", "recommendation"],
        ),
        ("BUYER", "업체 추천해줘", ["buyer"]),
        ("BUYER", "10번 품목 지난 협상 기록 보여줘", ["buyer"]),
        ("BUYER", "오늘 할 일 보여줘", ["buyer"]),
    ],
)
def test_chat_shows_agent_path_and_never_writes(client, channel, text, path):
    turn = client.post("/chat", json={"text": text, "channel": channel}).json()
    assert turn["path"] == path and turn["status"] == "DONE"
    assert {c["name"] for c in turn["calls"]} <= {"model", "T-06", "T-10", "T-26"}
    assert list(dict.fromkeys(c["agent_id"] for c in turn["calls"])) == list(dict.fromkeys(path))


def test_requester_status_needs_the_dummy_api(client):
    payload = {"text": "내 구매 요청 상태 조회", "channel": "REQUESTER"}
    turn = client.post("/chat", json=payload).json()
    assert (turn["status"], turn["reason"]) == ("STOPPED", "LOOKUP_UNAVAILABLE")
    assert turn["path"] == ["requester"] and "조회 결과를 확인하지 못해" in turn["answer"]


def test_client_cannot_start_a_business_agent(client):
    assert client.post("/chat", json={"text": "x", "channel": "metadata"}).status_code == 422


def test_metadata_limit_is_per_line_not_per_question(client):
    payload = {"text": "10번 품목 업체 추천해줘"}
    for _ in range(3):
        assert client.post("/chat", json=payload).json()["status"] == "DONE"
    last = client.post("/chat", json=payload).json()
    assert last["status"] == "STOPPED" and last["path"] == ["buyer", "recommendation"]
    assert last["calls"][-1]["status"] == "BLOCKED" and last["reason"] == "METADATA_NOT_RESERVED"


@pytest.mark.parametrize("data", [{"text": " "}, {"text": "x" * 2001}, {"text": "x", "agent": "x"}])
def test_invalid_chat_request(client, data):
    assert client.post("/chat", json=data).status_code == 422


def test_other_origins_cannot_use_the_model(client):
    payload = {"mode": "anthropic", "text": "질문"}
    assert (
        client.post("/chat", headers={"Origin": "https://example.org"}, json=payload).status_code
        == 403
    )
    assert client.post("/chat", headers={"Host": "example.org"}, json=payload).status_code == 400


@pytest.mark.parametrize(
    "invalid",
    [
        {"ANTHROPIC_API_KEY": " "},
        {"LLM_PROVIDER": "private"},
        {"LLM_MODEL_DEFAULT": ""},
        {
            "VENFIT_MAX_CALLS": "",
            "VENFIT_MAX_TOKENS": "private",
            "VENFIT_MAX_USD": "0",
            "VENFIT_INPUT_USD_PER_M": "-1",
            "VENFIT_OUTPUT_USD_PER_M": "NaN",
        },
    ],
)
def test_live_mode_reports_only_invalid_setting_names(client, monkeypatch, invalid):
    monkeypatch.setattr(local_chat, "load_dotenv", lambda *_: None)
    monkeypatch.setattr(local_chat, "local_anthropic_model", local_anthropic_model)
    for name, value in {
        "LLM_PROVIDER": "anthropic",
        "LLM_MODEL_DEFAULT": "test-model",
        "ANTHROPIC_API_KEY": "private",
        **invalid,
    }.items():
        monkeypatch.setenv(name, value)
    error = client.post("/chat", json={"mode": "anthropic", "text": "테스트"})
    assert error.status_code == 503
    assert all(name in error.text for name in invalid)
    assert "private" not in error.text


def test_live_mode_requires_explicit_selection_and_local_config(client, monkeypatch):
    monkeypatch.setattr(local_chat, "load_dotenv", lambda *_: None)

    def missing():
        raise ValueError("private setting")

    monkeypatch.setattr(local_chat, "local_anthropic_model", missing)
    payload = {"mode": "anthropic", "text": "테스트"}
    error = client.post("/chat", json=payload)
    assert error.status_code == 503 and "private" not in error.text
    monkeypatch.setattr(
        local_chat,
        "local_anthropic_model",
        lambda: FixedChatModel(reply=lambda messages: AIMessage(content=messages[-1].text)),
    )
    monkeypatch.setattr(local_chat, "metered", lambda model, request: model)
    assert client.post("/chat", json=payload).json()["answer"] == "테스트"
