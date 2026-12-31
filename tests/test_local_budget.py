import asyncio
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from venfit_agent.harness import ExecutionHarness, RunContext
from venfit_agent.harness.permissions import RunStoppedError

from .fakes import metered
from .fakes.backend import FakeBackend, grant_test_tools
from .fakes.chat import FixedChatModel
from .fakes.tools.server import create_app, headers

BASE = "/tools/v1/runs/run-demo"
START = dict(
    status="STARTED", agent="buyer", judgmentName="briefing", modelId="demo", estimatedCostUsd=1
)


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "demo.sqlite"), headers=headers("harness")) as api:
        yield api


def test_budget_reservation_settlement_and_unconfirmed_cost(client):
    def remaining():
        result = client.get(BASE + "/budget").json()["data"]["remaining"]
        assert isinstance(result["costUsd"], str)
        return {**result, "costUsd": float(result["costUsd"])}

    before = remaining()
    call = client.post(BASE + "/usage", json=START).json()["data"]
    assert remaining()["costUsd"] == before["costUsd"] - 1
    result = dict(
        llmUsageId=call["llmUsageId"], status="PASS", costUsd=0.25, inputTokens=3, outputTokens=2
    )
    assert client.post(BASE + "/usage", json=result).json()["data"]["status"] == "PASS"
    assert remaining()["tokens"] == before["tokens"] - 5
    assert remaining()["costUsd"] == before["costUsd"] - 0.25
    rejected = client.post(BASE + "/usage", json={**result, "costUsd": 0})
    assert rejected.status_code == 409
    second = client.post(BASE + "/usage", json=START).json()["data"]
    client.post(BASE + "/usage", json={**second, "status": "ERROR"})
    assert remaining()["costUsd"] == before["costUsd"] - 1.25
    assert remaining()["calls"] == before["calls"] - 2


def test_budget_limits_and_ownership(client):
    usage = BASE + "/usage"
    denied = client.post(usage, json={**START, "estimatedCostUsd": 11})
    assert denied.status_code == 429
    assert denied.json()["error"]["code"] == "USAGE_LIMIT_REACHED"
    assert client.post(usage, json={**START, "estimatedCostUsd": -1}).status_code == 422
    call = client.post(usage, json=START).json()["data"]
    result = {**call, "status": "PASS", "costUsd": 0.1, "inputTokens": 1_000_000}
    assert (
        client.post(
            "/tools/v1/runs/chat-demo/usage",
            headers=headers("harness", run="chat-demo"),
            json=result,
        ).status_code
        == 403
    )
    assert client.post(usage, json=result).status_code == 200
    assert client.post(usage, json=START).status_code == 429
    assert client.get(BASE + "/budget", headers=headers("buyer")).status_code == 403


def test_only_r02_can_finish_and_retry_same_result(client):
    def finish(body, agent="quotation", run="run-demo"):
        return client.post(
            f"/tools/v1/runs/{run}/finish", headers=headers(agent, run=run), json=body
        )

    done = {"status": "STOPPED", "reason": "BUYER_HOLD"}
    assert finish(done, run="chat-demo").status_code == 403
    for agent in ("harness", "buyer", "requester", "intake", "metadata", "event"):
        assert finish(done, agent).status_code == 403
    for body in (
        {"status": "FAILED"},
        {"status": "FAILED", "reason": " "},
        {"status": "STOPPED"},
        {"status": "STOPPED", "reason": "TOOL_CALL_LIMIT"},
    ):
        assert finish(body).status_code == 422
    for agent in ("recommendation", "quotation", "negotiation", "handoff"):
        assert finish(done, agent).json()["data"] == {"taskRunId": "run-demo", "status": "STOPPED"}
    assert finish({"status": "DONE"}).status_code == 403
    assert client.get(BASE + "/budget").status_code == 403


@pytest.mark.parametrize(
    ("first", "again"),
    [
        ({"status": "DONE", "reason": "ignored"}, {"status": "DONE"}),
        ({"status": "FAILED", "reason": "x" * 501}, {"status": "FAILED", "reason": "x" * 500}),
    ],
)
def test_finish_compares_the_stored_reason(client, first, again):
    for body in (first, again):
        r = client.post(BASE + "/finish", headers=headers("quotation"), json=body)
        assert r.status_code == 200, r.text


@pytest.fixture
def paid(tmp_path, monkeypatch):
    monkeypatch.setattr(metered, "LEDGER", tmp_path / "paid.sqlite3")
    for name, value in (
        ("MAX_CALLS", "1"),
        ("MAX_TOKENS", "100000"),
        ("MAX_USD", "1"),
        ("INPUT_USD_PER_M", "1"),
        ("OUTPUT_USD_PER_M", "5"),
    ):
        monkeypatch.setenv("VENFIT_" + name, value)
    monkeypatch.setenv("LLM_MODEL_DEFAULT", "fake")
    calls = []

    async def request(method, path, payload=None):
        calls.append((method, path, payload))
        if method == "GET":
            return {"remaining": {"calls": 10, "tokens": 100000, "costUsd": 10, "timeSec": 600}}
        return {"llmUsageId": "usage-demo", "status": payload["status"]}

    return request, calls


def test_paid_meter_reserves_before_bound_model_and_shares_cap_with_judge(paid):
    request, calls = paid

    def respond(messages):
        assert [x[0] for x in calls] == ["GET", "POST"]
        assert calls[1][2]["status"] == "STARTED"
        return AIMessage(
            content="ok", usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}
        )

    model = FixedChatModel(reply=respond)
    wrapper = metered.metered(model, request)
    result = asyncio.run(wrapper.bind_tools(FakeBackend().tools()).ainvoke("question"))
    assert result.text == "ok"
    assert calls[-1][2]["status"] == "PASS"
    assert calls[-1][2]["costUsd"] == 0.00002
    assert wrapper.usage[0]["costUsd"] == 0.00002
    judge = metered.metered(model, request, purpose="judge")
    with pytest.raises(RunStoppedError, match="USAGE_LIMIT_REACHED"):
        asyncio.run(judge.ainvoke("judge prompt"))
    assert sum(1 for m, _, p in calls if m == "POST" and p["status"] == "STARTED") == 1


@pytest.mark.parametrize(("name", "value"), [("MAX_USD", "0.000001"), ("MAX_TOKENS", "1")])
def test_independent_caps_stop_harness_before_call(paid, monkeypatch, name, value):
    request, calls = paid
    monkeypatch.setenv("VENFIT_" + name, value)
    model = FixedChatModel(reply=lambda _: pytest.fail("called a paid model"))
    scope = RunContext(
        tenant_id="demo",
        actor_id="buyer",
        task_run_id="run-demo",
        trace_id="trace",
        agent_id="quotation",
    )
    result = asyncio.run(ExecutionHarness(metered.metered(model, request)).run(scope, "hello"))
    assert result.status == "STOPPED"
    assert result.reason == "USAGE_LIMIT_REACHED"
    assert all(m != "POST" for m, _, _ in calls)


def test_failed_last_call_still_counts_and_records_unknown_cost(paid):
    request, calls = paid

    def timeout(messages):
        raise TimeoutError("do not persist")

    wrapper = metered.metered(FixedChatModel(reply=timeout), request)
    with pytest.raises(TimeoutError):
        asyncio.run(wrapper.ainvoke("question"))
    assert calls[-1][2]["status"] == "ERROR"
    assert calls[-1][2]["costUsd"] is None
    assert "do not persist" not in repr(calls)
    with pytest.raises(RunStoppedError):
        asyncio.run(wrapper.ainvoke("retry"))
    with closing(sqlite3.connect(metered.LEDGER)) as db:
        estimated, actual = db.execute("SELECT estimated_usd,usd FROM paid").fetchone()
        assert float(estimated) > 0 and actual is None


def test_http_usage_with_harness_preserves_first_tool_result_on_limit(client, paid):
    async def request(method, path, payload=None):
        response = client.request(
            method, "/tools/v1" + path, headers=headers("harness", run="chat-demo"), json=payload
        )
        return response.json()["data"]

    def reply(messages):
        return AIMessage(content="", tool_calls=[{"name": "T-06", "args": {}, "id": "brief"}])

    model = metered.metered(FixedChatModel(reply=reply), request)
    harness = ExecutionHarness(model, FakeBackend().tools(), lookup_permissions=grant_test_tools)
    scope = RunContext(
        tenant_id="demo",
        actor_id="buyer",
        task_run_id="chat-demo",
        trace_id="trace",
        stage="DEMO",
        agent_id="buyer",
        channel="BUYER",
        conversation_id="chat",
        turn_id="turn",
    )
    result = asyncio.run(harness.run(scope, "brief", allowed_tools={"T-06"}))
    assert (result.status, result.reason) == ("STOPPED", "USAGE_LIMIT_REACHED")
    assert [a.tool_id for a in result.artifacts] == ["T-06"]
    usage = client.get(BASE + "/budget").json()["data"]["perModel"]
    assert len(usage) == 1 and usage[0]["calls"] == 1 and float(usage[0]["costUsd"]) > 0


def test_meter_requires_valid_rates_without_contacting_provider(paid, monkeypatch):
    request, calls = paid
    monkeypatch.delenv("VENFIT_INPUT_USD_PER_M")
    with pytest.raises(ValueError):
        metered.metered(FixedChatModel(reply=lambda _: pytest.fail("paid")), request)
    assert calls == []
