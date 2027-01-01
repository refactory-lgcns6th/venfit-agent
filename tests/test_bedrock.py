"""The language model on AWS. Nothing here calls AWS or a paid model."""

import ast
import asyncio
import importlib
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain.tools import tool
from pydantic import BaseModel, Field

from venfit_agent import quotes
from venfit_agent.harness import ExecutionHarness, RunContext, middleware, model
from venfit_agent.harness.model import LocalModelConfigError, chat_model
from venfit_agent.harness.permissions import role_permissions
from venfit_agent.harness.progress import observe
from venfit_agent.main import app, lifespan
from venfit_agent.service import verify_caller

from .fakes.converse import Converse, call_tool, text
from .test_quotes_api import ANSWER, BODY, PATH

PROFILE = "arn:aws:bedrock:ap-northeast-2:111122223333:application-inference-profile/abc123example"
SECRET = "합성 거래 조건"
SOURCE = Path(model.__file__).parents[1]


def response_formats():
    """Every response_format the product gives the harness, so that a new one is checked too."""
    for path in sorted(SOURCE.rglob("*.py")):
        module = ".".join(path.relative_to(SOURCE.parent).with_suffix("").parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ExecutionHarness":
                for word in node.keywords:
                    if word.arg == "response_format":
                        yield module, ast.unparse(word.value)


FORMATS = sorted(set(response_formats()))


@pytest.fixture
def settings(monkeypatch):
    for name, value in {
        "LLM_PROVIDER": "bedrock",
        "LLM_MODEL_DEFAULT": PROFILE,
        "AWS_ACCESS_KEY_ID": "test-only",
        "AWS_SECRET_ACCESS_KEY": "test-only",
        "AWS_REGION": "us-east-1",  # Never used: the region is fixed.
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def aws(settings, monkeypatch):
    # Anything the fake does not answer would leave this computer, such as a profile lookup.
    sent = "botocore.httpsession.URLLib3Session.send"
    monkeypatch.setattr(sent, lambda self, request: pytest.fail(f"AWS로 나감: {request.url}"))
    build = model.bedrock_client

    def start(reply):
        fake = Converse(reply)
        monkeypatch.setattr(model, "bedrock_client", lambda **kw: fake.attach(build(**kw)))
        return fake

    return start


def run(harness, prompt=SECRET, **kwargs):
    scope = RunContext(
        task_run_id="run-1",
        trace_id="trace-1",
        agent_id="requester",
        stage="CHAT",
        channel="REQUESTER",
        conversation_id="conversation-1",
        turn_id="turn-1",
    )
    return asyncio.run(harness.run(scope, prompt, **kwargs))


def test_asks_the_profile_in_seoul(aws):
    fake = aws(lambda body: text("답변"))
    seen = []
    with observe(seen.append):
        result = run(ExecutionHarness(chat_model(), system_prompt="지시문"))
    assert (result.status, result.answer) == ("DONE", "답변")
    assert fake.urls == [
        f"https://bedrock-runtime.ap-northeast-2.amazonaws.com/model/{PROFILE}/converse"
    ]
    [body] = fake.sent
    assert body["system"] == [{"text": "지시문"}]
    assert body["messages"] == [{"role": "user", "content": [{"text": SECRET}]}]
    assert body["inferenceConfig"] == {"maxTokens": 16_000}
    # The ARN holds the account number, so records and notifications carry the model's name.
    [call] = result.calls
    assert (call.model_id, call.input_tokens, call.output_tokens) == (model.BEDROCK_MODEL, 7, 3)
    assert {event["name"] for event in seen} == {model.BEDROCK_MODEL}


def test_tool_result_goes_back_to_the_model(aws):
    @tool("T-05")
    def status(item_name: str) -> str:
        """진행 상태를 조회한다."""
        return f"{item_name} 견적 요청 중"

    def reply(body):
        done = "toolResult" in body["messages"][-1]["content"][0]
        return text("견적 요청 중입니다.") if done else call_tool("T-05", {"item_name": "너트"})

    fake = aws(reply)
    harness = ExecutionHarness(chat_model(), [status], lookup_permissions=role_permissions)
    result = run(harness, allowed_tools={"T-05"})
    assert (result.status, result.answer) == ("DONE", "견적 요청 중입니다.")
    assert [(call.name, call.status) for call in result.calls] == [
        ("model", "OK"),
        ("T-05", "OK"),
        ("model", "OK"),
    ]
    first, second = fake.sent
    assert [t["toolSpec"]["name"] for t in first["toolConfig"]["tools"]] == ["T-05"]
    # Claude refuses a tool result whose own earlier thinking and call are missing or changed.
    assert second["messages"][1]["content"] == call_tool("T-05", {"item_name": "너트"})
    [answer] = second["messages"][2]["content"]
    assert answer["toolResult"]["toolUseId"] == "call-1"
    assert answer["toolResult"]["content"] == [{"text": "너트 견적 요청 중"}]


def test_product_reads_a_quote_through_bedrock(aws, monkeypatch):
    fake = aws(lambda body: text(ANSWER))
    monkeypatch.setitem(app.dependency_overrides, verify_caller, lambda: None)
    quotes._extractor.cache_clear()
    try:
        response = TestClient(app).post(PATH, json=BODY)
    finally:
        quotes._extractor.cache_clear()
    assert response.status_code == 200
    assert response.json()["pdf"]["quotedQty"]["value"] == "2"
    assert len(fake.sent) == 1


@pytest.mark.parametrize(("module", "name"), FORMATS)
def test_bedrock_takes_every_response_format(aws, module, name):
    fake = aws(lambda body: text("{}"))
    schema = getattr(importlib.import_module(module), name)
    result = run(ExecutionHarness(chat_model(), response_format=schema))
    # The empty answer itself may be wrong, but the request must not be refused.
    assert result.reason != "MODEL_ERROR"
    assert "outputConfig" in fake.sent[0]


def test_response_format_check_finds_them_and_sees_a_refusal(aws):
    class Short(BaseModel):
        name: str = Field(min_length=1)

    aws(lambda body: text({"name": "a"}))
    assert len(FORMATS) >= 14
    assert run(ExecutionHarness(chat_model(), response_format=Short)).reason == "MODEL_ERROR"


@pytest.mark.parametrize(("status", "attempts"), [(400, 1), (403, 1), (429, 3), (500, 3)])
def test_failure_is_not_logged_with_the_input(aws, monkeypatch, caplog, status, attempts):
    monkeypatch.setattr(middleware, "RETRY_DELAYS", (0, 0))
    caplog.set_level(logging.INFO)
    fake = aws(lambda body: status)
    result = run(ExecutionHarness(chat_model()))
    assert (result.status, result.reason) == ("FAILED", "MODEL_ERROR")
    assert len(fake.sent) == attempts
    assert "model call failed" in caplog.text
    assert SECRET not in caplog.text and PROFILE not in caplog.text


def test_slow_models_leave_room_for_the_tool_api(aws, monkeypatch):
    """A tool call looks up its address in the threads that the model calls are holding."""
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)  # A t3a.large node.
    answered = threading.Event()

    def reply(body):
        answered.wait(20)
        return text("답변")

    fake = aws(reply)

    async def call():
        async with lifespan(app):
            bedrock = chat_model()
            waiting = [asyncio.create_task(bedrock.ainvoke("합성 질문")) for _ in range(50)]
            try:
                async with asyncio.timeout(10):
                    while len(fake.sent) < len(waiting):
                        await asyncio.sleep(0.01)
                    await asyncio.get_running_loop().getaddrinfo("localhost", 80)
            finally:
                answered.set()
            return await asyncio.gather(*waiting)

    assert len(asyncio.run(call())) == 50


def test_silent_bedrock_ends_at_the_time_limit(settings, monkeypatch):
    async def silent(reader, writer):
        await reader.read()
        writer.close()

    async def call():
        async with await asyncio.start_server(silent, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", f"http://127.0.0.1:{port}")
            started = time.monotonic()
            with pytest.raises(Exception) as failed:
                await asyncio.wait_for(chat_model(timeout=0.3).ainvoke("합성 질문"), 5)
            return type(failed.value).__name__, time.monotonic() - started

    name, seconds = asyncio.run(call())
    assert name == "ReadTimeoutError" and seconds < 4


@pytest.mark.parametrize("value", [None, "", " "])
def test_missing_model_is_a_setting_error(aws, monkeypatch, value):
    fake = aws(lambda body: text("답변"))
    monkeypatch.delenv("LLM_MODEL_DEFAULT")
    if value is not None:
        monkeypatch.setenv("LLM_MODEL_DEFAULT", value)
    with pytest.raises(LocalModelConfigError, match="LLM_MODEL_DEFAULT"):
        chat_model()
    assert not fake.sent


@pytest.mark.parametrize("provider", [None, "", "openai", "Bedrock"])
def test_unknown_provider_gets_no_model(aws, monkeypatch, provider):
    monkeypatch.delenv("LLM_PROVIDER")
    if provider is not None:
        monkeypatch.setenv("LLM_PROVIDER", provider)
    with pytest.raises(LocalModelConfigError, match="LLM_PROVIDER"):
        chat_model()


def test_laptop_needs_no_aws_library():
    code = (
        "import sys; sys.modules['boto3'] = sys.modules['langchain_aws'] = None\n"
        "import venfit_agent.main\n"
        "from venfit_agent.harness.model import chat_model\n"
        "assert chat_model().model == 'test-model'"
    )
    env = os.environ | {
        "PYTHONPATH": str(SOURCE.parent),
        "LLM_PROVIDER": "anthropic",
        "LLM_MODEL_DEFAULT": "test-model",
        "ANTHROPIC_API_KEY": "test-only",
    }
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_every_feature_picks_its_model_by_environment():
    """local_anthropic_model is for local tools. On AWS a feature that calls it would stop."""
    users = [
        path.name
        for path in SOURCE.rglob("*.py")
        if "local_anthropic_model" in path.read_text(encoding="utf-8")
    ]
    assert users == ["model.py"]
