import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx
import pytest
import uvicorn

from venfit_agent.chat import ChatExecution, resolve_chat
from venfit_agent.harness import ExecutionHarness
from venfit_agent.log import setup_logging
from venfit_agent.main import app

from . import local_chat
from .fakes.chat import FixedChatModel
from .test_harness import buyer

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["ts", "level", "service", "trace_id", "pr_id", "agent_id", "msg"]


@pytest.fixture
def logs(capsys):
    root = logging.getLogger()
    saved = root.handlers[:]
    for name in ("uvicorn", "uvicorn.access"):  # as uvicorn's default log config does
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.addHandler(logging.StreamHandler())
        logger.propagate = False

    def read():
        out, err = capsys.readouterr()
        assert err == ""
        return [json.loads(line) for line in out.splitlines()]

    yield read
    root.handlers = saved


def test_model_error_is_one_json_line_without_the_error_text(logs):
    setup_logging()

    def reply(_):
        raise ValueError("synthetic prompt text")

    scope = buyer(purchase_request_id="pr-demo")
    asyncio.run(ExecutionHarness(FixedChatModel(reply=reply)).run(scope, "합성 업무"))
    [line] = logs()
    assert list(line) == FIELDS and line.pop("ts").endswith("+00:00")
    assert line == {
        "level": "WARNING",
        "service": "agent",
        "trace_id": "trace",
        "pr_id": "pr-demo",
        "agent_id": "buyer",
        "msg": "model call failed: ValueError",
    }


def test_uvicorn_lines_use_the_same_format_and_hide_exception_text(logs):
    setup_logging()
    try:
        raise ValueError("synthetic prompt text")
    except ValueError:
        logging.getLogger("uvicorn.error").exception("Exception in ASGI application\n")
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "127.0.0.1:1", "GET", "/healthz", "1.1", 200
    )
    error, access = logs()
    assert list(error) == FIELDS and "synthetic" not in json.dumps(error)
    assert error["msg"].startswith("Exception in ASGI application: ValueError (")
    assert list(access) == [*FIELDS, "status"] and access["status"] == 200


def test_library_error_keeps_the_calling_line_without_the_error_text(logs):
    setup_logging()
    try:
        datetime.strptime("synthetic prompt text", "%Y")
    except ValueError:
        logging.getLogger("uvicorn.error").exception("Exception in ASGI application")
    [line] = logs()
    assert f"{__file__}:" in line["msg"] and "_strptime.py:" in line["msg"]
    assert "synthetic" not in line["msg"]


def test_service_applies_the_format_and_keeps_a_disabled_access_log_silent():
    code = """
import logging
access = logging.getLogger("uvicorn.access")
access.setLevel(logging.INFO)
access.propagate = False  # as uvicorn does for --no-access-log
import venfit_agent.main
access.info("hidden")
logging.getLogger("venfit_agent").warning("shown")
"""
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ | {"PYTHONPATH": "src"},
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    [line] = done.stdout.splitlines()
    assert json.loads(line)["msg"] == "shown" and done.stderr == ""


def test_crash_while_answering_is_logged_with_the_callers_trace_id(logs, monkeypatch):
    """답변 도중의 오류와 접속 기록은 uvicorn이 남기므로 실제 서버로 확인한다."""

    async def crash(self, text):
        raise ValueError("synthetic prompt text")

    monkeypatch.setattr(ChatExecution, "run", crash)
    monkeypatch.setitem(app.dependency_overrides, resolve_chat, local_chat.resolve_mock_chat)
    setup_logging()
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive()
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        turn = {"taskRunId": "r", "conversationId": "c", "turnId": "t", "channel": "BUYER"}
        # 형식이 다른 번호는 로그에 남기지 않고 새로 만든다.
        for trace in ("ab" * 16, "bad id"):
            with pytest.raises(httpx.RemoteProtocolError):
                httpx.post(
                    f"http://127.0.0.1:{port}/agent/v1/chat",
                    json=turn | {"text": "일반 질문"},
                    headers={"Authorization": "Bearer local-mock", "X-Trace-Id": trace},
                )
    finally:
        server.should_exit = True
        thread.join()
    lines = [line for line in logs() if "/chat" in line["msg"] or "ValueError" in line["msg"]]
    first, second = lines[:2], lines[2:]
    assert [line["trace_id"] for line in first] == ["ab" * 16] * 2
    assert len(second) == 2 and len({line["trace_id"] for line in second}) == 1
    assert len(second[0]["trace_id"]) == 32 and second[0]["trace_id"] != "ab" * 16
    assert "synthetic" not in json.dumps(lines)
