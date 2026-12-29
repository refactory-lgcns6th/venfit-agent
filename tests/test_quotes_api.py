"""R-04: request checks, the response format of the backend, and which failures it may retry."""

import asyncio
import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from venfit_agent import quotes
from venfit_agent.main import app
from venfit_agent.quotes import resolve_extractor
from venfit_agent.service import verify_caller
from venfit_agent.tools.quotation import extractor

from .fakes.chat import FixedChatModel

PATH = "/agent/v1/quotes/extract"
RUN = str(uuid4())
TRACE = uuid4().hex
BODY = {
    "taskRunId": RUN,
    "purchaseRequestId": str(uuid4()),
    "purchaseRequestLineId": str(uuid4()),
    "mailBody": "견적서를 보내드립니다.",
    "markdown": "| V-1 | 가상 밸브 | 2 | EA |\n| G-1 | 가상 가스켓 | 5 | EA |",
    "itemName": "가상 밸브",
    "itemCode": "V-1",
    "specs": None,
}
ANSWER = {
    "item_matches": [{"source": "pdf", "matched": True, "reason": "품번이 같음"}],
    "findings": [
        {
            "source": "pdf",
            "field": "quotedQty",
            "value": "2",
            "snippet": "| V-1 | 가상 밸브 | 2 | EA |",
        }
    ],
}


@pytest.fixture
def ask(monkeypatch):
    seen = []

    def post(body=BODY, answer=ANSWER):
        def reply(messages):
            seen.append(messages[-1].text)
            if isinstance(answer, Exception):
                raise answer
            return AIMessage(content=json.dumps(answer))

        harness = extractor(FixedChatModel(reply=reply))
        monkeypatch.setitem(app.dependency_overrides, resolve_extractor, lambda: harness)
        return TestClient(app).post(PATH, json=body, headers={"X-Trace-Id": TRACE})

    post.seen = seen
    return post


def test_values_of_the_requested_item(ask):
    response = ask()
    assert response.status_code == 200 and response.headers["X-Trace-Id"] == TRACE
    pdf = response.json()["pdf"]
    assert (pdf["itemMatched"], pdf["itemMatchReason"]) == (True, "품번이 같음")
    assert pdf["quotedQty"] == {
        "value": "2",
        "snippet": "| V-1 | 가상 밸브 | 2 | EA |",
        "location": "pdf:L1",
    }
    assert pdf["finalAmount"] is None
    # The names of QuoteExtractor.Fields. The backend fails on a name it does not know.
    assert set(pdf) == set(
        "vendorQuoteNo rawItemText itemMatched itemMatchReason quotedQty uom finalAmount "
        "unitPrice deliveryDate leadTimeDays leadTimeBasis deliveryRaw moq priceTerms "
        "paymentTerms validUntil".split()
    )


@pytest.mark.parametrize(
    "change", [{"itemCode": None}, {"itemCode": " "}, {"mailBody": ""}, {"specs": {"specList": []}}]
)
def test_optional_values_may_be_missing(ask, change):
    assert ask(BODY | change).status_code == 200


@pytest.mark.parametrize(
    "change",
    [
        {"itemName": None},
        {"itemName": " "},
        {"taskRunId": "run-1"},
        {"mailBody": " ", "markdown": None},
        {"requestedQty": 2},
    ],
)
def test_wrong_input_never_reaches_the_model(ask, change):
    response = ask(BODY | change)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_FAILED"
    assert ask.seen == []


@pytest.mark.parametrize("answer", [ConnectionError("secret"), {"findings": "없음"}])
def test_failed_extraction_can_be_retried(ask, answer):
    response = ask(answer=answer)
    assert response.status_code == 503 and "secret" not in response.text
    assert response.json()["error"]["traceId"] == response.headers["X-Trace-Id"] == TRACE


def test_slow_model_stops_before_the_backend_gives_up(ask, monkeypatch):
    async def slow(*args):
        await asyncio.sleep(5)

    monkeypatch.setattr(quotes, "TIMEOUT", 0.01)
    monkeypatch.setattr(quotes, "extract", slow)
    assert ask().status_code == 503


def test_caller_and_model_settings_are_checked(monkeypatch):
    for name in ("LLM_PROVIDER", "CALLER_TOKEN_ISSUER"):
        monkeypatch.delenv(name, raising=False)
    client = TestClient(app)
    assert client.post(PATH, json=BODY).status_code == 401
    monkeypatch.setitem(app.dependency_overrides, verify_caller, lambda: None)
    assert client.post(PATH, json=BODY).status_code == 503
