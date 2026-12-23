import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from venfit_agent.main import app as service

from . import local_chat
from .fakes.chat import FixedChatModel

URL = "http://127.0.0.1:8010"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(local_chat, "load_dotenv", lambda *_: pytest.fail("read a real .env"))
    monkeypatch.setattr(local_chat, "local_anthropic_model", lambda: pytest.fail("live model"))
    with TestClient(local_chat.app, base_url=URL, headers={"Origin": URL}) as client:
        yield client


def test_only_local_app_serves_chat(client):
    assert "구매 담당자" in client.get("/").text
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
    assert client.post("/chat", json=payload).json()["answer"] == "테스트"
