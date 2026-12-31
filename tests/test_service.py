"""Shared by R-01~R-03: error envelope and backend caller verification."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from venfit_agent import chat, service
from venfit_agent.clients import backend
from venfit_agent.main import app as product
from venfit_agent.roles import AGENTS
from venfit_agent.service import install_errors, verify_caller

from .fakes.chat import FixedChatModel

BACKEND = "system:serviceaccount:venfit-app:backend"
KEY = rsa.generate_private_key(65537, 2048)
OTHER_KEY = rsa.generate_private_key(65537, 2048)
TURN = {
    "taskRunId": "run-03",
    "conversationId": "conversation-01",
    "turnId": "turn-02",
    "channel": "BUYER",
    "text": "오늘 할 일 보여줘",
}


class Sample(BaseModel, extra="forbid"):
    text: str


app = FastAPI()
install_errors(app)


@app.post("/agent/v1/sample")
@app.post("/other")
def sample(body: Sample): ...


@app.get("/agent/v1/protected", dependencies=[Depends(verify_caller)])
def protected(): ...


class Issuer:
    """The cluster's public key endpoint on loopback, so the real key client is tested."""

    def __init__(self):
        self.status, self.fetches = 200, 0
        self.publish(("key-1", KEY))

        class Keys(BaseHTTPRequestHandler):
            def do_GET(handler):
                self.fetches += 1
                handler.send_response(self.status if handler.path == "/keys" else 404)
                handler.end_headers()
                handler.wfile.write(self.body)

            def log_message(handler, *args): ...

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Keys)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def publish(self, *keys):
        to_jwk = jwt.algorithms.RSAAlgorithm.to_jwk
        jwks = [to_jwk(key.public_key(), as_dict=True) | {"kid": kid} for kid, key in keys]
        self.body = json.dumps({"keys": jwks}).encode()

    def token(self, *, key=KEY, kid="key-1", alg="RS256", drop=None, **claims):
        now = int(time.time())
        body = {
            "iss": self.url,
            "aud": ["venfit-agent"],
            "sub": BACKEND,
            "iat": now,
            "nbf": now,
            "exp": now + 600,
        } | claims
        body.pop(drop, None)
        return jwt.encode(body, key, algorithm=alg, headers={"kid": kid})


@pytest.fixture
def issuer(monkeypatch):
    service._key_client.cache_clear()  # A reused port must not bring back old keys.
    issuer = Issuer()
    monkeypatch.setenv("CALLER_TOKEN_ISSUER", issuer.url)
    monkeypatch.setenv("CALLER_TOKEN_AUDIENCE", "venfit-agent")
    monkeypatch.setenv("CALLER_ALLOWED_SUBJECT", BACKEND)
    yield issuer
    issuer.server.shutdown()
    issuer.server.server_close()


def call(token):
    with TestClient(app) as client:
        return client.get("/agent/v1/protected", headers={"Authorization": f"Bearer {token}"})


def refused(response, status):
    code = {401: "AUTH_REQUIRED", 503: "POLICY_UNAVAILABLE"}[status]
    return response.status_code == status and response.json()["error"]["code"] == code


def test_run_apis_share_the_error_envelope():
    with TestClient(app) as client:
        response = client.post("/agent/v1/sample", json={"private": "원문"})
        other = client.post("/other", json={})
    error = response.json()["error"]
    assert response.status_code == 422 and error["code"] == "VALIDATION_FAILED"
    assert error["traceId"] == response.headers["x-trace-id"]
    assert "private" not in response.text and "원문" not in response.text
    assert other.status_code == 422 and "detail" in other.json()


def test_valid_token_passes(issuer):
    assert call(issuer.token()).status_code == 200
    assert call(issuer.token()).status_code == 200
    assert issuer.fetches == 1


@pytest.mark.parametrize(
    "change",
    [
        {"exp": 1},
        {"nbf": 9999999999},
        {"iss": "https://other.example"},
        {"aud": ["venfit-backend-tools"]},
        {"sub": "system:serviceaccount:venfit-app:scheduler"},
        {"drop": "exp"},
        {"drop": "iss"},
        {"drop": "aud"},
        {"drop": "sub"},
        {"key": OTHER_KEY},
        {"kid": "unknown", "key": OTHER_KEY},
        {"key": "x" * 32, "alg": "HS256"},
        {"key": None, "alg": "none"},
    ],
    ids=str,
)
def test_wrong_token_is_401(issuer, change):
    assert refused(call(issuer.token(**change)), 401)


def test_small_clock_difference_is_tolerated(issuer):
    now = int(time.time())
    assert call(issuer.token(iat=now + 20, nbf=now + 20)).status_code == 200
    assert call(issuer.token(exp=now - 20)).status_code == 200
    assert refused(call(issuer.token(iat=now + 60, nbf=now + 60)), 401)
    assert refused(call(issuer.token(exp=now - 40)), 401)


def test_token_pointing_to_a_non_rsa_key_is_401(issuer):
    jwk = jwt.algorithms.ECAlgorithm.to_jwk(
        ec.generate_private_key(ec.SECP256R1()).public_key(), as_dict=True
    )
    issuer.body = json.dumps({"keys": [jwk | {"kid": "key-1"}]}).encode()
    assert refused(call(issuer.token()), 401)


def test_missing_or_malformed_token_does_not_fetch_keys(issuer):
    with TestClient(app) as client:
        assert refused(client.get("/agent/v1/protected"), 401)
        basic = {"Authorization": "Basic YTpi"}
        assert refused(client.get("/agent/v1/protected", headers=basic), 401)
    assert refused(call("abc"), 401)
    assert issuer.fetches == 0


@pytest.mark.parametrize(
    ("status", "body"),
    [(500, b"{}"), (302, b""), (200, b"<html>"), (200, b"[]"), (200, b'{"keys": []}')],
)
def test_key_failure_is_503_and_recovers(issuer, status, body):
    good = issuer.body
    issuer.status, issuer.body = status, body
    assert refused(call(issuer.token()), 503)
    issuer.status, issuer.body = 200, good
    assert call(issuer.token()).status_code == 200


def test_unreachable_keys_are_503(issuer, monkeypatch):
    monkeypatch.setenv("CALLER_TOKEN_ISSUER", "http://127.0.0.1:1")
    assert refused(call(issuer.token()), 503)


@pytest.mark.parametrize("value", [None, ""])
@pytest.mark.parametrize(
    "name", ["CALLER_TOKEN_ISSUER", "CALLER_TOKEN_AUDIENCE", "CALLER_ALLOWED_SUBJECT"]
)
def test_missing_setting_is_503(issuer, monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    assert refused(call(issuer.token()), 503)


def test_rotated_key_is_accepted_and_an_outage_keeps_cached_keys(issuer):
    assert call(issuer.token()).status_code == 200
    issuer.publish(("key-1", KEY), ("key-2", OTHER_KEY))
    # The key client refetches for an unknown kid at most once per 30 seconds.
    service._key_client(issuer.url)._last_successful_fetch -= 31
    assert call(issuer.token(key=OTHER_KEY, kid="key-2")).status_code == 200

    issuer.status = 500
    assert call(issuer.token()).status_code == 200
    service._key_client(issuer.url)._last_successful_fetch -= 31
    assert refused(call(issuer.token(kid="key-3")), 503)
    issuer.status, issuer.body = 200, b'{"keys": []}'
    assert refused(call(issuer.token(kid="key-3")), 503)


def test_known_key_does_not_wait_for_an_unknown_key_lookup(issuer):
    assert call(issuer.token()).status_code == 200
    # PyJWT holds this lock while it downloads keys for an unknown kid.
    with ThreadPoolExecutor() as pool, service._key_client(issuer.url)._client_lock:
        assert pool.submit(call, issuer.token()).result(timeout=2).status_code == 200


@pytest.mark.parametrize("status", [401, 503])
def test_token_never_leaks(issuer, caplog, capsys, status):
    caplog.set_level(0)
    token = issuer.token(kid="private-kid", sub="private-caller")
    if status == 503:
        issuer.status = 500
    response = call(token)
    assert refused(response, status)
    [log] = [r for r in caplog.records if "서비스 토큰 확인 실패" in r.message]
    assert log.trace_id == response.headers["x-trace-id"]
    seen = response.text + str(response.headers) + caplog.text + "".join(capsys.readouterr())
    for secret in (*token.split("."), "private-kid", "private-caller"):
        assert secret not in seen


@pytest.fixture
def ask(issuer, monkeypatch, tmp_path):
    """제품 앱에 채팅을 보낸다. 모델 설정은 검사마다 새로 읽는다."""
    (tmp_path / "token").write_text("tool-token")
    monkeypatch.setenv("TOOL_API_URL", "http://backend:8081/tools/v1")
    monkeypatch.setenv("TOOL_API_TOKEN_FILE", str(tmp_path / "token"))

    def post(token=None, **patch):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with TestClient(product) as client:
            return client.post("/agent/v1/chat", json=TURN | patch, headers=headers)

    chat._requester.cache_clear()
    yield post
    chat._requester.cache_clear()


def test_r01_checks_the_caller_first(issuer, ask, monkeypatch):
    monkeypatch.setattr(chat, "local_anthropic_model", lambda: pytest.fail("모델을 만들면 안 됨"))
    assert refused(ask(taskRunId=""), 401)
    assert refused(ask(issuer.token(exp=1), channel="REQUESTER"), 401)
    assert ask(issuer.token(), taskRunId="").status_code == 422
    buyer = ask(issuer.token())
    assert refused(buyer, 503)
    assert buyer.json()["error"]["message"] == "구매 담당자 채팅은 아직 지원하지 않습니다."


def test_r01_without_model_settings_is_503(issuer, ask, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    response = ask(issuer.token(), channel="REQUESTER")
    assert refused(response, 503)
    assert response.json()["error"]["message"] == "모델 설정을 확인할 수 없습니다."


@pytest.mark.parametrize("name", ["TOOL_API_URL", "TOOL_API_TOKEN_FILE"])
def test_r01_without_tool_settings_is_503(issuer, ask, monkeypatch, name):
    monkeypatch.setattr(chat, "local_anthropic_model", lambda: pytest.fail("모델을 만들면 안 됨"))
    monkeypatch.delenv(name)
    response = ask(issuer.token(), channel="REQUESTER")
    assert refused(response, 503)
    assert response.json()["error"]["message"] == "도구 API 설정을 확인할 수 없습니다."


def test_r01_offers_the_status_lookup(issuer, ask, monkeypatch):
    """제품 서버의 상태 질문이 실제 도구로 백엔드를 부르고, 받은 값으로 답한다."""
    seen = []

    async def send(url, method, path, headers, *, params=None, **_):
        seen.append((method, url + path, headers["X-Pr-Id"], params))
        found = {"purchaseRequestId": "pr-3", "erpPrNo": "PR-0003", "stage": "RFQ"}
        return {"data": {"status": found | {"lines": [], "asOf": "2026-12-31T00:00:00Z"}}}

    def reply(messages):
        if messages[-1].type == "tool":
            return AIMessage("견적 요청까지 끝났습니다.")
        if messages[0].text.startswith(AGENTS["requester"].name):
            call = {"name": "T-05", "args": {"item_name": "너트"}, "id": "c1"}
            return AIMessage("", tool_calls=[call])
        return AIMessage(json.dumps({"intents": ["STATUS"]}))

    monkeypatch.setattr(backend, "send", send)
    monkeypatch.setattr(chat, "local_anthropic_model", lambda: FixedChatModel(reply=reply))
    draft = {"purchaseRequestId": "draft-01", "draftVersionNo": 1}
    response = ask(issuer.token(), channel="REQUESTER", text="너트 건 어때?", **draft)
    assert '"toolInvocationAllowed": true' in response.text
    assert "[PR-0003]\\n견적 요청까지 끝났습니다." in response.text
    url = "http://backend:8081/tools/v1/purchase-requests/draft-01/status"
    assert seen == [("GET", url, "draft-01", {"itemName": "너트"})]


def test_r01_answers_a_verified_requester(issuer, ask, monkeypatch):
    scopes = []
    run = chat.run_turn

    def spy(graph, scope, *args, **kwargs):
        scopes.append(scope)
        return run(graph, scope, *args, **kwargs)

    def reply(messages):
        if messages[0].text.startswith(AGENTS["requester"].name):
            return AIMessage("무엇을 도와드릴까요?")
        return AIMessage(json.dumps({"intents": ["GENERAL"]}))

    monkeypatch.setattr(chat, "run_turn", spy)
    monkeypatch.setattr(chat, "local_anthropic_model", lambda: FixedChatModel(reply=reply))
    draft = {"purchaseRequestId": "draft-01", "draftVersionNo": 1}
    response = ask(issuer.token(), channel="REQUESTER", text="안녕", **draft)
    assert response.status_code == 200 and "무엇을 도와드릴까요?" in response.text
    [scope] = scopes
    assert scope.model_dump(exclude_none=True) == {
        "task_run_id": "run-03",
        "trace_id": response.headers["x-trace-id"],
        "agent_id": "requester",
        "stage": "CHAT",
        "channel": "REQUESTER",
        "conversation_id": "conversation-01",
        "turn_id": "turn-02",
        "purchase_request_id": "draft-01",
    }
