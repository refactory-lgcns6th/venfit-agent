import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from . import experiments, local_chat
from .fakes.phoenix import Phoenix


def test_offline_repeats_are_isolated_and_unpaid(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "local_anthropic_model", lambda: pytest.fail("real model"))
    report = tmp_path / "report.json"
    asyncio.run(experiments.run(report, repeat=4, selected=["r01", "r04", "history", "r15"]))
    rows = json.loads(report.read_text())["runs"]
    assert len(rows) == 16
    assert all(
        row["passed"]
        and row["paidCalls"] == 0
        and row["costUsd"] == 0
        and row["phoenix"] == "disabled"
        for row in rows
    )
    assert all(row["tools"] == ["T-10"] for row in rows if row["case"] == "r04")
    assert len({row["traceId"] for row in rows}) == 16


def test_tracing_uses_allowlist_and_never_exports_answers(tmp_path):
    seen = []

    def capture(req):
        seen.append(req.content)
        return httpx.Response(200)

    px = Phoenix("http://127.0.0.1:6006", transport=httpx.MockTransport(capture))
    row = dict(
        case="r01",
        traceId="12" * 16,
        tools=["T-06"],
        status="DONE",
        reason=None,
        startNs=100,
        endNs=500,
        answer="1234 private@example.invalid",
        inputTokens=10,
        outputTokens=2,
    )
    assert asyncio.run(px.trace(row)) == "sent"
    decoded = ExportTraceServiceRequest.FromString(seen[0])
    assert decoded.resource_spans[0].scope_spans[0].spans[0].trace_id.hex() == row["traceId"]
    assert b"T-06" in seen[0] and b"private" not in seen[0] and b"1234" not in seen[0]
    with pytest.raises(ValueError):
        Phoenix("http://external.invalid:6006")


def test_repeated_experiments_export_one_span_without_content(tmp_path):
    seen = []

    def capture(req):
        seen.append(ExportTraceServiceRequest.FromString(req.content))
        return httpx.Response(200)

    px = Phoenix(transport=httpx.MockTransport(capture))
    px.start = px.record = lambda *_: asyncio.sleep(0, "sent")
    asyncio.run(experiments.run(tmp_path / "report.json", selected=["r01", "r04"], phoenix=px))
    assert len(seen) == 2
    for request in seen:
        [span] = request.resource_spans[0].scope_spans[0].spans
        assert {a.key for a in span.attributes} == {
            "openinference.span.kind",
            "metadata",
            "venfit.tools",
            "llm.token_count.prompt",
            "llm.token_count.completion",
        }
        metadata = next(a.value.string_value for a in span.attributes if a.key == "metadata")
        assert not {"answer", "path", "usage"} & json.loads(metadata).keys()


def test_phoenix_outage_does_not_change_scores_or_chat(tmp_path, monkeypatch):
    def offline(req):
        raise httpx.ConnectError("private")

    px = Phoenix("http://127.0.0.1:6006", transport=httpx.MockTransport(offline))
    report = tmp_path / "report.json"
    asyncio.run(experiments.run(report, repeat=1, selected=["r01"], phoenix=px))
    row = json.loads(report.read_text())["runs"][0]
    assert row["passed"] and row["phoenix"] == "missing" and "private" not in report.read_text()
    monkeypatch.setattr(local_chat, "local_phoenix", lambda: px)
    monkeypatch.delenv("TOOL_API_URL", raising=False)
    url = "http://127.0.0.1:8010"
    with TestClient(local_chat.app, base_url=url, headers={"Origin": url}) as c:
        data = c.post("/chat", json={"text": "오늘 할 일"}).json()
        assert data["phoenix"] == "missing" and "회신 1건" in data["answer"]


def test_rule_failure_cannot_pass_review(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps({"runs": [{"case": "bad", "repeat": 1, "passed": False, "reviews": []}]})
    )
    with pytest.raises(ValueError):
        experiments.review(report, "bad", 1, "pm", "pass", "clear")
    experiments.review(report, "bad", 1, "pm", "fail", "missing")
    assert json.loads(report.read_text())["runs"][0]["reviews"][0]["reason"] == "missing"


def test_ai_grading_is_opt_in_and_metered_with_real_tool_api(tmp_path, monkeypatch):
    from langchain_core.messages import AIMessage

    from .fakes import metered
    from .fakes.chat import FixedChatModel

    for key, value in {
        "VENFIT_MAX_CALLS": 1,
        "VENFIT_MAX_TOKENS": 100000,
        "VENFIT_MAX_USD": 1,
        "VENFIT_INPUT_USD_PER_M": 1,
        "VENFIT_OUTPUT_USD_PER_M": 5,
        "LLM_MODEL_DEFAULT": "stub",
    }.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setattr(metered, "LEDGER", tmp_path / "paid.sqlite")
    monkeypatch.setattr(experiments, "load_dotenv", lambda *_: None)

    def fixed(messages):
        return AIMessage(
            content='{"score":1,"reason":"명확함"}',
            usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        )

    monkeypatch.setattr(experiments, "local_anthropic_model", lambda: FixedChatModel(reply=fixed))
    rows = asyncio.run(
        experiments.run(tmp_path / "result.json", repeat=3, selected=["r01"], ai_judge=True)
    )["runs"]
    assert len(rows) == 2
    assert rows[0]["judgeScore"] == 1 and rows[0]["paidCalls"] == 1
    assert rows[0]["costUsd"] == rows[0]["judgeCostUsd"] == 0.00002
    assert rows[1]["judgeNote"] == "USAGE_LIMIT_REACHED" and rows[1]["paidCalls"] == 0


def test_offline_cli_refuses_all_paid_options():
    import os
    import subprocess
    import sys

    for option in ("--real", "--judge"):
        proc = subprocess.run(
            [sys.executable, "scripts/local.py", "eval", "--offline", option, "--case", "r01"],
            cwd=experiments.ROOT,
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2 and "--offline" in proc.stderr
