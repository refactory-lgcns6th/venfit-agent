"""R-02: accept once, answer at once, and always report the result through T-34."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from venfit_agent import runs
from venfit_agent.clients import backend
from venfit_agent.main import app
from venfit_agent.service import verify_caller

ID = str(uuid4())
COMPARE = {"task": "QUOTE_COMPARE", "input": {"quoteId": ID}}
# Synthetic input for every task name in R-02.
INPUTS = {
    "VENDOR_RECOMMEND": {"evalRunId": ID},
    "RECOMMEND_MORE": {"evalRunId": ID, "shownRound": 1},
    "RECOMMEND_RERUN": {"evalRunId": ID},
    "EVIDENCE_COLLECT": {"evalRunId": ID, "targets": [{"vendor": "sample"}]},
    "RFQ_DRAFT": {"rfqId": ID, "rfqVendorIds": [ID]},
    "REMINDER_DRAFT": {"rfqVendorIds": [ID]},
    "REINQUIRY_DRAFT": {"draftId": ID, "rfqVendorId": ID, "missingFields": ["납기"]},
    "NOTICE_DRAFT": {"draftIds": [ID], "rfqVendorIds": [ID], "reason": "요청 취소"},
    "QUOTE_COMPARE": {"quoteId": ID},
    "NEGO_TARGET": {"rfqVendorIds": [ID], "quoteComparisonId": ID},
    "NEGOTIATION_DRAFT": {"draftId": ID, "draftVersionId": ID},
    "LEGAL_REVIEW": {"draftId": ID, "versionNo": 1, "payloadHash": "sample"},
    "FINAL_REVIEW": {"quoteComparisonId": ID},
}


class Tools:
    """The backend's tool API on loopback. Records calls; T-17 can be held open."""

    def __init__(self):
        self.calls, self.compare, self.finish = [], (200, {"data": {}}), 200
        self.open = threading.Event()
        self.open.set()

        class Api(BaseHTTPRequestHandler):
            def do_POST(handler):
                body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
                self.calls.append((handler.path.removeprefix("/tools/v1"), handler.headers, body))
                if handler.path.endswith("/finish"):
                    status, answer = self.finish, {"data": {}}
                else:
                    self.open.wait(5)
                    status, answer = self.compare
                try:
                    handler.send_response(status)
                    handler.end_headers()
                    handler.wfile.write(json.dumps(answer).encode())
                except OSError:
                    pass  # The agent cancelled the call.

            def log_message(handler, *args): ...

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Api)
        self.url = f"http://127.0.0.1:{self.server.server_port}/tools/v1"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def wait_for(self, count):
        deadline = time.monotonic() + 5
        while len(self.calls) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(self.calls) >= count

    def finishes(self):
        return [body for path, _, body in self.calls if path.endswith("/finish")]


@pytest.fixture
def tools(monkeypatch, tmp_path):
    tools = Tools()
    (tmp_path / "token").write_text("tool-token")
    monkeypatch.setenv("TOOL_API_URL", tools.url)
    monkeypatch.setenv("TOOL_API_TOKEN_FILE", str(tmp_path / "token"))
    monkeypatch.setattr(backend, "FINISH_RETRY_DELAYS", (0, 0))
    monkeypatch.setitem(app.dependency_overrides, verify_caller, lambda: None)
    yield tools
    tools.open.set()
    tools.server.shutdown()
    tools.server.server_close()


def body(**changes):
    return {
        "taskRunId": str(uuid4()),
        "purchaseRequestLineId": str(uuid4()),
        "resume": False,
    } | (COMPARE | changes)


def post(client, run):
    return client.post("/agent/v1/runs", json=run)


def code(response):
    return response.status_code, response.json()["error"]["code"]


def test_compare_answers_before_the_work_ends_then_reports_done(tools):
    run = body()
    tools.open.clear()
    with TestClient(app) as client:
        response = post(client, run)
        assert (response.status_code, response.json()) == (202, {"taskRunId": run["taskRunId"]})
        assert response.headers["X-Trace-Id"]
        tools.wait_for(1)
        assert not tools.finishes()
        tools.open.set()
    line = run["purchaseRequestLineId"]
    assert [(path, sent) for path, _, sent in tools.calls] == [
        (f"/purchase-request-lines/{line}/comparisons", {}),
        (f"/runs/{run['taskRunId']}/finish", {"status": "DONE", "reason": None}),
    ]
    for _, headers, _ in tools.calls:
        assert headers["Authorization"] == "Bearer tool-token"
        assert (headers["X-Agent-Id"], headers["X-Run-Id"], headers["X-Pr-Line-Id"]) == (
            "quotation",
            run["taskRunId"],
            line,
        )


@pytest.mark.parametrize(
    ("status", "answer", "reason"),
    [
        (409, {"error": {"code": "NO_VALID_QUOTE"}}, "NO_VALID_QUOTE"),
        (502, "bad gateway", "HTTP_502"),
        (200, ["no envelope"], "ValueError"),
    ],
)
def test_failed_work_reports_the_reason(tools, status, answer, reason):
    tools.compare = status, answer
    with TestClient(app) as client:
        assert post(client, body()).status_code == 202
    assert tools.finishes() == [{"status": "FAILED", "reason": reason}]


def test_same_run_starts_once_while_running_and_after_it_ends(tools):
    run = body()
    tools.open.clear()
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
        tools.wait_for(1)
        assert post(client, run).status_code == 202
        assert post(client, run | {"resume": True}).status_code == 202
        tools.open.set()
        tools.wait_for(2)
        assert post(client, run).json() == {"taskRunId": run["taskRunId"]}
    assert len(tools.calls) == 2


def test_resume_without_a_running_task_is_409(tools):
    with TestClient(app) as client:
        assert code(post(client, body(resume=True))) == (409, "NOT_RESUMABLE")
    assert not tools.calls


@pytest.mark.parametrize("task", INPUTS)
def test_every_task_checks_its_input_and_only_compare_is_supported(tools, task):
    given = INPUTS[task]
    bad = [{}, given | {"extra": 1}] + [given | {name: None} for name in given]
    bad += [given | {name: []} for name, value in given.items() if isinstance(value, list)]
    with TestClient(app) as client:
        for wrong in bad:
            assert code(post(client, body(task=task, input=wrong))) == (422, "VALIDATION_FAILED")
        assert not tools.calls
        response = post(client, body(task=task, input=given))
    if task == "QUOTE_COMPARE":
        assert response.status_code == 202
    else:
        assert code(response) == (422, "VALIDATION_FAILED")
        assert "지원하지 않는" in response.json()["error"]["message"]
        assert not tools.calls


@pytest.mark.parametrize(
    "change",
    [{"task": "UNKNOWN"}, {"taskRunId": "../x"}, {"purchaseRequestLineId": None}, {"x": 1}],
)
def test_invalid_request_is_422(tools, change):
    with TestClient(app) as client:
        assert code(post(client, body(**change))) == (422, "VALIDATION_FAILED")
    assert not tools.calls


def test_missing_token_is_401_before_anything_runs(tools):
    app.dependency_overrides.pop(verify_caller)
    with TestClient(app) as client:
        assert code(post(client, body())) == (401, "AUTH_REQUIRED")
    assert not tools.calls


@pytest.mark.parametrize("name", ["TOOL_API_URL", "TOOL_API_TOKEN_FILE"])
@pytest.mark.parametrize("value", [None, "/missing"])
def test_unusable_tool_settings_are_503_so_the_backend_retries(tools, monkeypatch, name, value):
    monkeypatch.delenv(name) if value is None else monkeypatch.setenv(name, value)
    with TestClient(app) as client:
        assert code(post(client, body())) == (503, "POLICY_UNAVAILABLE")
    assert not tools.calls


def test_shutdown_reports_unfinished_work_as_failed(tools, monkeypatch):
    monkeypatch.setattr(runs, "WORK_GRACE", 0.05)
    tools.open.clear()
    with TestClient(app) as client:
        assert post(client, body()).status_code == 202
        tools.wait_for(1)
    assert tools.finishes() == [{"status": "FAILED", "reason": "SERVER_SHUTDOWN"}]


def test_undelivered_report_is_logged(tools, caplog):
    tools.finish = 503
    run = body()
    with TestClient(app) as client:
        assert post(client, run).status_code == 202
    assert len(tools.finishes()) == 3
    assert any(run["taskRunId"] in r.getMessage() for r in caplog.records if r.levelname == "ERROR")
