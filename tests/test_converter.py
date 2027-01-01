"""R-05 without the PDF libraries: which failures the backend may retry, and staying responsive."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from venfit_agent.converter import app
from venfit_agent.service import verify_caller
from venfit_agent.tools import pdf


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, verify_caller, lambda: None)
    with TestClient(app) as client:
        yield lambda content=b"%PDF", **kwargs: client.post("/convert", content=content, **kwargs)


def test_markdown_and_scan_mark_come_back(post, monkeypatch):
    seen = []

    def convert(content):
        seen.append(content)
        return pdf.Converted("# 견적서", True)

    monkeypatch.setattr(pdf, "to_markdown", convert)
    response = post(headers={"X-Trace-Id": "a" * 32})
    assert response.json() == {"markdown": "# 견적서", "scanned": True}
    assert seen == [b"%PDF"] and response.headers["X-Trace-Id"] == "a" * 32


def test_file_that_can_never_be_read_is_422_with_its_reason(post, monkeypatch, caplog):
    def fail(content):
        raise pdf.UnreadableError("읽을 수 없는 이유")

    monkeypatch.setattr(pdf, "to_markdown", fail)
    response = post()
    assert response.status_code == 422
    assert response.json()["error"]["message"] == "읽을 수 없는 이유"
    monkeypatch.setattr(pdf, "MAX_BYTES", 3)
    monkeypatch.setattr(pdf, "to_markdown", lambda content: pytest.fail("너무 큰 파일"))
    error = post().json()["error"]
    assert (error["code"], error["message"]) == ("VALIDATION_FAILED", pdf.TOO_LARGE)
    logged = [r.message for r in caplog.records if "판독 실패" in r.message]
    assert logged == ["PDF 판독 실패"] * 2
    assert "읽을 수 없는 이유" not in caplog.text and pdf.TOO_LARGE not in caplog.text


def test_unexpected_error_is_503_without_its_message(post, monkeypatch):
    def fail(content):
        raise RuntimeError("secret")

    monkeypatch.setattr(pdf, "to_markdown", fail)
    response = post()
    assert response.status_code == 503 and "secret" not in response.text


def test_second_file_gets_503_at_once_while_health_answers(post, monkeypatch):
    started, finish = threading.Event(), threading.Event()

    def inspect(content):
        started.set()
        assert finish.wait(5)
        return set(), False

    monkeypatch.setattr(pdf, "_inspect", inspect)
    monkeypatch.setitem(sys.modules, "docling.datamodel.base_models", _Stub())
    monkeypatch.setitem(sys.modules, "docling_core.types.doc", _Stub())
    with ThreadPoolExecutor() as pool:
        first = pool.submit(post)
        assert started.wait(5)
        try:
            busy = post()
            assert busy.status_code == 503 and "다른 파일" in busy.text
            client = TestClient(app)
            assert [client.get(p).status_code for p in ("/healthz", "/readyz")] == [200, 200]
        finally:
            finish.set()
        assert first.result().status_code == 422
    assert post().status_code == 422  # The first file released the lock.


class _Stub:
    ConversionStatus = DocumentStream = FailureCategory = ContentLayer = None


def test_caller_is_checked():
    assert TestClient(app).post("/convert", content=b"%PDF").status_code == 401
