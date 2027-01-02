import asyncio
from contextlib import closing
from pathlib import Path

import pytest
from anthropic import APITimeoutError
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.graph.state import CompiledStateGraph

from venfit_agent import quotes, runs
from venfit_agent.harness.model import local_anthropic_model
from venfit_agent.main import app
from venfit_agent.tools import rfq_mail


def test_server_health_and_readiness():
    with TestClient(app) as client:
        health = client.get("/healthz")
        ready = client.get("/readyz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        assert ready.status_code == 200
        assert ready.json() == {"status": "ready"}


def test_server_is_not_ready_before_startup():
    with closing(TestClient(app)) as client:
        assert client.get("/readyz").status_code == 503


def test_langchain_graph_runs_offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    model = GenericFakeChatModel(messages=iter(["pong"]))
    graph = create_agent(model=model, tools=[])
    assert isinstance(graph, CompiledStateGraph)

    result = graph.invoke({"messages": [{"role": "user", "content": "ping"}]})
    assert result["messages"][-1].content == "pong"


def test_example_config_builds_local_models_without_calling_them(monkeypatch):
    example = Path(__file__).resolve().parents[1] / ".env.example"
    settings = dotenv_values(example, interpolate=False)
    key_is_blank = settings.pop("ANTHROPIC_API_KEY", None) == ""
    assert key_is_blank
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    model = local_anthropic_model()
    assert model.model == settings["LLM_MODEL_DEFAULT"]
    assert model.max_retries == 0
    assert local_anthropic_model(upper=True).model == settings["LLM_MODEL_UPPER"]


def test_model_call_gives_up_when_the_connection_stalls(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL_DEFAULT", "test-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    assert local_anthropic_model().default_request_timeout == 60

    async def silent(reader, writer):
        await reader.read()  # 요청만 받고 답하지 않는다.
        writer.close()

    async def call():
        async with await asyncio.start_server(silent, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")
            await asyncio.wait_for(local_anthropic_model(timeout=0.2).ainvoke("합성 질문"), 3)

    with pytest.raises(APITimeoutError):
        asyncio.run(call())


@pytest.mark.parametrize(
    ("module", "build", "writer", "limit"),
    [
        (quotes, quotes._extractor, "quotes.extractor", quotes.TIMEOUT),
        (runs, runs.reinquiry_writer, "runs.writer", rfq_mail.TIMEOUT),
        (runs, runs.rfq_writer, "tools.rfq_mail.writer", rfq_mail.TIMEOUT),
        (runs, runs.reminder_writer, "tools.followup_mail.reminder_writer", rfq_mail.TIMEOUT),
        (runs, runs.notice_writer, "tools.followup_mail.notice_writer", rfq_mail.TIMEOUT),
        (runs, runs.target_writer, "tools.negotiation_target.writer", rfq_mail.TIMEOUT),
        (runs, runs.negotiation_writer, "tools.negotiation_mail.writer", rfq_mail.TIMEOUT),
        (runs, runs.legal_questioner, "tools.legal_review.questioner", rfq_mail.TIMEOUT),
        (runs, runs.legal_reviewer, "tools.legal_review.reviewer", rfq_mail.TIMEOUT),
    ],
)
def test_long_tasks_keep_their_own_time_limit(monkeypatch, module, build, writer, limit):
    # 모델이 먼저 끊으면 시간 초과가 아니라 모델 오류로 보고된다.
    given = []
    monkeypatch.setattr(module, "chat_model", lambda **kwargs: given.append(kwargs))
    monkeypatch.setattr(f"venfit_agent.{writer}", lambda model: None)
    build.__wrapped__()
    assert given == [{"timeout": limit}]


@pytest.mark.parametrize("missing", ["LLM_PROVIDER", "LLM_MODEL_DEFAULT", "ANTHROPIC_API_KEY"])
def test_local_model_fails_closed_on_missing_config(monkeypatch, missing):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL_DEFAULT", "test-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match=missing):
        local_anthropic_model()
