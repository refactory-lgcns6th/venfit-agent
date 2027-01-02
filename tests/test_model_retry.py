"""Which model errors are tried again, how often and for how long (SYS-10)."""

import asyncio
import json
import time

import pytest
from botocore.exceptions import ConnectionClosedError, ConnectTimeoutError, NoCredentialsError
from langchain.messages import AIMessage, ToolMessage
from langchain.tools import tool

from venfit_agent.harness import ExecutionHarness, RunContext, middleware
from venfit_agent.harness.model import chat_model
from venfit_agent.harness.permissions import ToolGrant

from .fakes.chat import FixedChatModel
from .fakes.converse import text
from .test_bedrock import aws, settings  # noqa: F401

SCOPE = RunContext(
    task_run_id="run-1",
    trace_id="trace-1",
    agent_id="requester",
    stage="CHAT",
    channel="REQUESTER",
    conversation_id="conversation-1",
    turn_id="turn-1",
)


class Busy(Exception):
    status_code = 429


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """No real waiting. Returns the waits that were asked for."""
    asked = []
    sleep = asyncio.sleep

    async def skip(seconds):
        asked.append(seconds)
        await sleep(0)

    monkeypatch.setattr(middleware.asyncio, "sleep", skip)
    return asked


def run(harness, **kwargs):
    return asyncio.run(harness.run(SCOPE, "합성 질문", **kwargs))


def statuses(result):
    return [call.status for call in result.calls]


def failing(*errors):
    """A model that raises these in order and then answers."""
    left = list(errors)

    def reply(messages):
        if left:
            raise left.pop(0)
        return AIMessage("답변")

    return FixedChatModel(reply=reply)


def test_busy_model_is_asked_again_and_every_attempt_is_recorded(waits, monkeypatch):
    spread = []
    monkeypatch.setattr(middleware, "uniform", lambda *ends: spread.append(ends) or 1.25)
    result = run(ExecutionHarness(failing(Busy("비공개"), Busy("비공개"))))
    assert (result.status, result.answer) == ("DONE", "답변")
    assert statuses(result) == ["ERROR", "ERROR", "OK"]
    assert waits == [1.25, 5] and spread == [(1, 1.5)] * 2


def test_model_that_stays_busy_fails_after_three_attempts():
    result = run(ExecutionHarness(failing(*[Busy()] * 5)))
    assert (result.status, result.reason) == ("FAILED", "MODEL_ERROR")
    assert statuses(result) == ["ERROR"] * 3


@pytest.mark.parametrize("error", [ValueError(), TimeoutError()])
def test_other_errors_are_not_tried_again(waits, error):
    result = run(ExecutionHarness(failing(error)))
    assert (result.reason, statuses(result), waits) == ("MODEL_ERROR", ["ERROR"], [])


@pytest.mark.parametrize(
    ("reply", "attempts"),
    [
        (408, 3),
        (429, 3),
        (500, 3),
        (503, 3),
        (ConnectionClosedError(endpoint_url="x"), 3),
        (ConnectTimeoutError(endpoint_url="x"), 3),
        (400, 1),
        (403, 1),
        (424, 1),
        (NoCredentialsError(), 1),
    ],
)
def test_bedrock_errors(aws, reply, attempts):  # noqa: F811
    def answer(body):
        if isinstance(reply, Exception):
            raise reply
        return reply

    fake = aws(answer)
    result = run(ExecutionHarness(chat_model()))
    assert result.reason == "MODEL_ERROR"
    assert len(fake.sent) == len(result.calls) == attempts


def test_bedrock_recovers(aws):  # noqa: F811
    replies = [503, text("답변")]
    aws(lambda body: replies.pop(0))
    assert run(ExecutionHarness(chat_model())).answer == "답변"


@pytest.mark.parametrize(
    ("asked_to_wait", "waited"),
    [
        ("10", [10, 10]),
        ("2", [2, 5]),  # Shorter than the second wait of the harness.
        ("54", [54]),  # The second one would pass the limit of 60 seconds.
        ("90", []),
        ("inf", []),
        ("nan", [1.25, 5]),
        ("-5", [1.25, 5]),
        ("soon", [1.25, 5]),
    ],
)
def test_wait_the_server_asks_for(aws, waits, monkeypatch, asked_to_wait, waited):  # noqa: F811
    monkeypatch.setattr(middleware, "uniform", lambda *ends: 1.25)
    now = [0.0]
    sleep = middleware.asyncio.sleep

    async def pass_time(seconds):
        now[0] += seconds
        await sleep(seconds)

    monkeypatch.setattr(middleware.asyncio, "sleep", pass_time)
    clock = asyncio.BaseEventLoop.time
    monkeypatch.setattr(asyncio.BaseEventLoop, "time", lambda loop: clock(loop) + now[0])
    fake = aws(lambda body: 529)
    fake.error_headers["Retry-After"] = asked_to_wait
    result = run(ExecutionHarness(chat_model()))
    assert result.reason == "MODEL_ERROR"
    assert waits == waited and len(fake.sent) == len(waited) + 1


def anthropic_answers(monkeypatch, status, headers=(), details=None):
    """Ask a server that always fails so. Returns the result and how often it was asked."""
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL_DEFAULT", "test-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    asked = []

    async def refuse(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        size = next(line for line in head.lower().split(b"\r\n") if b"content-length" in line)
        await reader.readexactly(int(size.split(b":")[1]))
        asked.append(status)
        if status:  # None hangs up without an answer.
            error = {"type": "x", "message": "x", "details": details}
            body = json.dumps({"type": "error", "error": error})
            lines = [f"HTTP/1.1 {status} x", "content-type: application/json", "connection: close"]
            lines += [*headers, f"content-length: {len(body)}", "", body]
            writer.write("\r\n".join(lines).encode())
            await writer.drain()
        writer.close()

    async def call():
        async with await asyncio.start_server(refuse, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")
            return await ExecutionHarness(chat_model()).run(SCOPE, "합성 질문")

    return asyncio.run(call()), len(asked)


@pytest.mark.parametrize(
    ("status", "attempts"), [(429, 3), (529, 3), (None, 3), (400, 1), (401, 1), (404, 1)]
)
def test_anthropic_errors(monkeypatch, status, attempts):
    result, asked = anthropic_answers(monkeypatch, status)
    assert result.reason == "MODEL_ERROR"
    assert asked == len(result.calls) == attempts


@pytest.mark.parametrize(
    ("status", "headers", "details", "waited"),
    [
        (429, ["Retry-After: 10"], None, [10, 10]),
        (500, ["X-Should-Retry: false", "Retry-After: 10"], None, []),
        (409, ["X-Should-Retry: true"], None, [1.25, 5]),
        # The spend limit of the month comes as a 429 too.
        (429, [], {"error_code": "enforced_spend_limit_reached"}, []),
        (429, [], {"error_code": "ramp_limit_exceeded"}, [1.25, 5]),
    ],
)
def test_anthropic_says_whether_and_when(monkeypatch, waits, status, headers, details, waited):
    monkeypatch.setattr(middleware, "uniform", lambda *ends: 1.25)
    result, asked = anthropic_answers(monkeypatch, status, headers, details)
    assert result.reason == "MODEL_ERROR"
    assert waits == waited and asked == len(waited) + 1


def test_no_attempt_starts_without_time_left(waits):
    model = failing(Busy(), Busy())
    model.metadata = {"time_limit": 3}  # Enough for the first wait, not for the second.
    result = run(ExecutionHarness(model))
    assert (result.reason, statuses(result)) == ("MODEL_ERROR", ["ERROR"] * 2)
    assert len(waits) == 1


def test_slow_attempts_together_stay_within_one_limit(monkeypatch):
    monkeypatch.setattr(middleware, "RETRY_DELAYS", (0, 0))
    times = []

    class Slow(FixedChatModel):
        async def _agenerate(self, *args, **kwargs):
            times.append(time.monotonic())
            try:
                # The first attempt is cut off after 0.6 of 1 second. The second never answers.
                await asyncio.wait_for(asyncio.Event().wait(), 0.6 if len(times) == 1 else None)
            except TimeoutError:
                raise Busy from None
            finally:
                times.append(time.monotonic())

    model = Slow(reply=lambda _: None, metadata={"time_limit": 1})
    answer = ExecutionHarness(model).run(SCOPE, "합성 질문")
    result = asyncio.run(asyncio.wait_for(answer, 5))
    assert (result.reason, statuses(result)) == ("MODEL_ERROR", ["ERROR"] * 2)
    assert times[-1] - times[0] < 1.4


@pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
def test_models_tell_the_harness_their_time_limit(settings, monkeypatch, provider):  # noqa: F811
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    assert chat_model(timeout=110).metadata["time_limit"] == 110


def test_permission_taken_away_while_waiting_stops_the_retry(monkeypatch):
    allowed = [True]

    async def lookup(scope):
        return ToolGrant(scope=scope, running=allowed[0], tools=frozenset({"T-05"}))

    @tool("T-05")
    def status() -> str:
        """진행 상태를 조회한다."""
        return "견적 요청 중"

    asked = []

    def reply(messages):
        asked.append(messages[-1].type)
        if isinstance(messages[-1], ToolMessage):
            allowed[0] = False
            raise Busy
        return AIMessage("", tool_calls=[{"name": "T-05", "args": {}, "id": "c1"}])

    harness = ExecutionHarness(FixedChatModel(reply=reply), [status], lookup_permissions=lookup)
    result = run(harness, allowed_tools={"T-05"})
    assert (result.status, result.reason) == ("STOPPED", "PERMISSION_DENIED")
    assert asked == ["human", "tool"]
