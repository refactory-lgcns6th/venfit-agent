import asyncio
import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from venfit_agent.harness import ExecutionHarness
from venfit_agent.log import setup_logging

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
