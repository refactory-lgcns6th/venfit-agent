"""Loopback-only manual checks. This app is separate from venfit_agent.main."""

import json
import os
import re
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import time_ns
from typing import Literal
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from venfit_agent.chat import (
    ChatExecution,
    ChatTurn,
    RequesterExecution,
    install_chat,
    resolve_chat,
)
from venfit_agent.consent import splitter
from venfit_agent.harness import ExecutionHarness, RunContext
from venfit_agent.harness.model import LocalModelConfigError, local_anthropic_model
from venfit_agent.harness.progress import collect_content
from venfit_agent.intent import classifier
from venfit_agent.orchestration import AgentGraph
from venfit_agent.roles import AGENTS
from venfit_agent.service import ApiError, Bearer, install_errors
from venfit_agent.tools.rfq_mail import draft_mails, writer

from .fakes.backend import FakeBackend, FakePermissions, FakeReservations
from .fakes.chat import FixedChatModel
from .fakes.http_tools import LOOKUPS, HttpTools, summary
from .fakes.lab import install_lab, same_origin
from .fakes.lab_turn import asks_definition, requester_lookup, requests_write
from .fakes.metered import metered
from .fakes.phoenix import local_phoenix, span_name

app = FastAPI(openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
reservations = FakeReservations()
LINE = re.compile(r"(?<!\d)10\s*(?:번|행)|\bline-10\b", re.IGNORECASE)
PROMPT = (
    "벤핏 로컬 테스트다. 한국어로 간단히 답한다. "
    "업무 정보는 모의 도구 결과만 근거로 삼는다. 오늘 할 일은 T-06으로 한 번 조회한다. "
    "APPROVAL_PENDING 조회 실패는 승인 대기 건수 미확인으로 표시한다. "
    "T-26은 예시 품목 10번의 기록만 제공한다. 일반 질문에는 도구가 필요 없다. "
    "등록·발송·승인·전송은 할 수 없으며 실행했다고 답하지 않는다."
)


class Question(BaseModel, extra="forbid", str_strip_whitespace=True):
    text: str = Field(min_length=1, max_length=2000)
    mode: Literal["mock", "anthropic"] = "mock"
    channel: Literal["BUYER", "REQUESTER"] = "BUYER"


DIST = Path(__file__).parent / "chat_ui" / "dist"
for folder in ("assets", "brand"):
    app.mount(f"/{folder}", StaticFiles(directory=DIST / folder, check_dir=False))


@app.get("/")
async def index():
    headers = {
        "X-Frame-Options": "DENY",
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'",
    }
    if not (DIST / "index.html").is_file():
        return HTMLResponse(
            "<meta charset=utf-8><h1>벤핏 채팅 화면 빌드가 필요합니다</h1>"
            "<p>요청자와 구매 담당자 화면을 준비하려면 저장소에서 다음 명령을 실행한 뒤 새로고침하세요.</p>"
            "<pre>npm ci --prefix tests/chat_ui\nnpm run build --prefix tests/chat_ui</pre>",
            headers=headers,
            status_code=503,
        )
    return FileResponse(DIST / "index.html", headers=headers)


def handoff(name: str) -> AIMessage:
    return AIMessage(content=json.dumps({"delegate_to": name}))


def briefing_text(data: dict) -> str:
    groups = data["groups"]
    replies = sum(item["type"] == "REPLY_ARRIVED" for item in groups["DUE_TODAY"])
    lines = [f"오늘 확인할 회신 {replies}건이 있습니다."] if replies else []
    for group, title in (
        ("OVERDUE", "기한 초과"),
        ("DUE_TODAY", "오늘"),
        ("UPCOMING", "예정"),
        ("NO_DUE", "기한 없음"),
    ):
        if groups[group]:
            lines.append(title)
            for item in sorted(groups[group], key=lambda entry: entry.get("dueAt") or ""):
                target = item.get("purchaseRequestLineId") or item["purchaseRequestId"]
                lines.append(f"• {target} · {item['nextAction']}")
    if data["meta"]["partial"]:
        failed = data["meta"]["failedSources"]
        subject = "승인 대기 목록은" if failed == ["APPROVAL_PENDING"] else "일부 업무는"
        lines.append(f"{subject} 조회에 실패해 건수를 확인할 수 없습니다.")
    return "\n".join(lines) or "조회된 업무가 없습니다."


def buyer_intent(question: str, http=False) -> str:
    text = question.replace(" ", "")
    if requests_write(text):
        return "WRITE"
    if asks_definition(text):
        return "GENERAL"
    if http:
        if "지난대화" in text or "이전대화" in text:
            return "T-23"
        for keyword, name in (
            ("상태", "T-05"),
            ("거래실적", "T-08"),
            ("업체인증", "T-09"),
            ("저장된추천", "T-28"),
        ):
            if keyword in text and LINE.search(question):
                return name
    if "기록" in text or "이력" in text:
        return "HISTORY"
    if any(word in text for word in ("추천해", "재추천", "견적비교", "협상")):
        return "LINE_TASK"
    if any(word in text for word in ("할일", "브리핑", "회신", "승인", "업무")):
        return "BRIEFING"
    return "GENERAL"


def mock_reply(messages, *, http=False) -> AIMessage:
    last = messages[-1]
    if isinstance(last, ToolMessage):
        if http and last.name != "T-06":
            return AIMessage(content=summary(last.name, json.loads(last.text)))
        if last.name == "T-26":
            return AIMessage(content=last.text)
        return AIMessage(content=briefing_text(json.loads(last.text)))

    role = messages[0].text.splitlines()[0]
    if role == AGENTS["requester"].name:
        return requester_reply(last.text)
    if role == AGENTS["intake"].name:
        return AIMessage(
            content="요청 접수 단계입니다. 희망 입고일을 알려주세요. 아직 등록되지 않았습니다."
        )
    if role == AGENTS["quotation"].name:
        return AIMessage(content="견적 단계입니다. 모의 환경에 비교할 견적서가 없습니다.")
    if role == AGENTS["negotiation"].name:
        return AIMessage(content="협상 단계입니다. 협상할 견적과 희망 조건을 확인해 주세요.")
    if role == AGENTS["recommendation"].name:
        if "수집 결과 재검토" in messages[0].text:
            return AIMessage(content="품질 인증 근거를 확인하지 못해 이번 추천을 보류했습니다.")
        return handoff("metadata")
    if role == AGENTS["metadata"].name:
        return AIMessage(content="모의 업체의 품질 인증 근거 미확인")
    return buyer_reply(last.text, http)


def requester_reply(question: str) -> AIMessage:
    text = question.replace(" ", "")
    if requester_lookup(text):
        return AIMessage(
            content="모의 환경에서 요청자 본인의 구매요청 상태 조회는 아직 지원하지 않습니다."
        )
    if "구매요청" in text or "보완" in text:
        return handoff("intake")
    return AIMessage(content="요청자 모드에서는 ‘볼트 10개 구매 요청’을 입력해 보세요.")


def buyer_reply(question: str, http=False) -> AIMessage:
    text = question.replace(" ", "")
    intent = buyer_intent(question, http)
    if intent == "WRITE":
        name = "U-054"  # Verify rejection before dispatch. No send tool is registered.
    elif intent == "HISTORY":
        if not LINE.search(question):
            return AIMessage(
                content="모의 품목은 10번만 준비되어 있어요. ‘10번 품목 기록 보여줘’라고 입력해 보세요."
            )
        name = "T-26"
    elif intent == "LINE_TASK":
        if not LINE.search(question):
            return AIMessage(content="테스트할 품목행을 지정해 주세요. 예시 품목은 10번입니다.")
        if "협상" in text:
            return handoff("negotiation")
        return handoff("quotation" if "견적비교" in text else "recommendation")
    elif intent in LOOKUPS:
        name = intent
    elif intent == "BRIEFING":
        name = "T-06"
    else:
        return AIMessage(
            content="모의 모델에서는 오늘 할 일과 10번 품목의 기록, 업체 추천, 견적 비교, 협상을 확인할 수 있어요."
        )
    return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": "demo-call"}])


def mock_execution(
    turn: ChatTurn, model=None, *, backend=None, prompt=PROMPT, vendor_id=None
) -> ChatExecution:
    # Turn permissions are rebuilt even for a restored conversation.
    buyer = turn.channel == "BUYER"
    intent = buyer_intent(turn.text, backend is not None) if buyer else "GENERAL"
    line = intent in {"HISTORY", "LINE_TASK", "T-05", "T-08", "T-09", "T-28"} and bool(
        LINE.search(turn.text)
    )
    scope = RunContext(
        tenant_id="demo",
        actor_id="local-buyer" if buyer else "local-requester",
        agent_id="buyer" if buyer else "requester",
        stage="DEMO",
        channel=turn.channel,
        task_run_id=turn.task_run_id,
        trace_id=uuid4().hex,
        conversation_id=turn.conversation_id,
        turn_id=turn.turn_id,
        purchase_request_id="pr-demo" if line else turn.purchase_request_id,
        purchase_request_line_id="line-10" if line else turn.purchase_request_line_id,
    )
    tools = set()
    handoffs = set()
    if not buyer:
        handoffs.add("intake")
    elif intent == "BRIEFING":
        tools.add("T-06")
    elif intent == "HISTORY" and line:
        tools.add("T-26")
    elif intent == "LINE_TASK" and line:
        handoffs.update({"recommendation", "metadata", "quotation", "negotiation"})
    elif intent in LOOKUPS:
        tools.add(intent)
    permissions = FakePermissions(scope)
    if backend:
        permissions.data["actors"]["local-buyer"]["buyer"] = list(LOOKUPS)
    if model is None:
        model = FixedChatModel(reply=partial(mock_reply, http=True) if backend else mock_reply)
    harness = ExecutionHarness(
        model,
        backend.tools(vendor_id) if backend else FakeBackend().tools(),
        lookup_permissions=permissions,
        system_prompt=prompt,
    )
    return ChatExecution(
        scope=scope,
        graph=AgentGraph(harness, reserve_metadata=backend.reserve if backend else reservations),
        intent_kind=intent,
        allowed_tools=frozenset(tools),
        allowed_handoffs=frozenset(handoffs),
    )


def local_tools():
    url = os.getenv("TOOL_API_URL")
    if not url:
        return None
    try:
        return HttpTools(url)
    except ValueError:
        raise HTTPException(503, "로컬 더미 API의 주소를 확인해 주세요.") from None


def mock_intents(messages) -> AIMessage:
    text = json.loads(messages[-1].text)["요청자의 말"].replace(" ", "")
    if asks_definition(text):
        intent = "GENERAL"
    elif requester_lookup(text):
        intent = "STATUS"
    elif "보완" in text:
        intent = "DRAFT_UPDATE"
    else:
        intent = "NEW_REQUEST" if "구매요청" in text else "GENERAL"
    return AIMessage(content=json.dumps({"intents": [intent]}))


def mock_requester(turn: ChatTurn) -> RequesterExecution:
    execution = mock_execution(turn)
    return RequesterExecution(
        scope=execution.scope,
        graph=execution.graph,
        classifier=classifier(FixedChatModel(reply=mock_intents)),
        # 모의 분류는 의도를 하나만 골라 나누기까지 가지 않는다.
        splitter=splitter(FixedChatModel(reply=mock_intents)),
    )


def resolve_mock_chat(turn: ChatTurn, credentials: Bearer) -> ChatExecution | RequesterExecution:
    if not credentials or credentials.credentials != "local-mock":
        raise ApiError(401, "AUTH_REQUIRED", "로컬 테스트용 인증값을 확인해 주세요.")
    if turn.channel == "REQUESTER":
        return mock_requester(turn)
    return mock_execution(turn, backend=local_tools())


install_errors(app)
install_chat(app)
app.dependency_overrides[resolve_chat] = resolve_mock_chat


@app.post("/chat")
async def chat(question: Question, request: Request):
    same_origin(request)
    return await execute(question)


def call_row(record, model=None):
    """The same record Phoenix receives, without nanoseconds that JavaScript cannot represent."""
    row = asdict(record)
    row["ms"] = (row.pop("end_ns") - row.pop("start_ns")) // 1_000_000
    tokens = (record.input_tokens, record.output_tokens)
    paid = model and None not in tokens
    return row | {
        "label": span_name(record),
        "cost_usd": float(model.cost(*tokens)) if paid else None,
    }


def paid_model():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    try:
        backend = local_tools() or HttpTools()
        return backend, metered(local_anthropic_model(), backend.request)
    except LocalModelConfigError as exc:
        raise HTTPException(503, str(exc)) from None
    except ValueError:
        raise HTTPException(
            503, ".env의 Anthropic 키·모델·한도·단가 설정을 확인해 주세요."
        ) from None


async def execute(question, session=None, vendor_id=None):
    model = None
    backend = local_tools()
    if question.mode == "anthropic":
        backend, model = paid_model()
        if session:
            model.history = [
                (HumanMessage if m["role"] == "user" else AIMessage)(content=m["text"])
                for m in session["messages"][:-1]
                if m["role"] in {"user", "assistant"} and m["text"]
            ]
    turn = ChatTurn(
        taskRunId=uuid4().hex,
        conversationId=session["id"] if session else uuid4().hex,
        turnId=uuid4().hex,
        channel=question.channel,
        text=question.text,
    )
    execution = mock_execution(turn, model, backend=backend, vendor_id=vendor_id)
    phoenix = local_phoenix()
    # Only this function opts in. The R-01 route and experiments never collect content.
    with collect_content() if phoenix else nullcontext() as content:
        start = time_ns()
        result = await execution.run(turn.text)
        end = time_ns()
    calls = [call_row(c, model) for c in result.calls]

    def total(key):
        values = [c[key] for c in calls if c["name"] == "model"]
        return sum(values) if values and None not in values else None

    usage = dict(
        inputTokens=total("input_tokens"),
        outputTokens=total("output_tokens"),
        costUsd=total("cost_usd"),
        intent=execution.intent_kind,
        allowedTools=sorted(execution.allowed_tools),
    )
    answer = result.answer
    if result.reason == "MODEL_ERROR":
        for item in result.artifacts:
            if item.tool_id == "T-06":
                answer = (
                    briefing_text(item.data) + "\nAI 요약을 완료하지 못해 확인된 업무만 표시합니다."
                )
    trace = "disabled"
    if phoenix:
        root = uuid4().hex[:16]
        content[root] = {"input": turn.text} | ({"output": answer} if answer else {})
        if model and session:
            # Metered adds earlier turns after the harness has recorded its own messages.
            for call in calls:
                if call["name"] == "model":
                    kept = content[call["span_id"]]
                    system, *rest = kept["input"]
                    kept["input"] = [system, *model.history, *rest]
        trace = await phoenix.trace(
            dict(
                spanId=root,
                case="chat",
                traceId=execution.scope.trace_id,
                startNs=start,
                endNs=end,
                status=result.status,
                reason=result.reason,
                tools=[c.name for c in result.calls if c.name != "model"],
                model=question.mode,
                latencyMs=round((end - start) / 1e6, 2),
                **usage,
            ),
            session=turn.conversation_id,
            records=[*result.steps, *result.calls],
            content=content,
        )
    return {
        **usage,
        "phoenix": trace,
        "phoenixUrl": phoenix.url if phoenix else None,
        "traceId": execution.scope.trace_id,
        "path": result.path,
        "roles": [AGENTS[agent].name for agent in result.path],
        "status": result.status,
        "answer": answer,
        "reason": result.reason,
        "steps": [call_row(s) for s in result.steps],
        "calls": calls,
        "artifacts": result.artifacts,
    }


async def run_session(session, text, mode, vendor_id=None):
    question = Question(text=text, channel=session["user"]["role"].upper(), mode=mode)
    return await execute(question, session, vendor_id)


def mock_mail(messages):
    asked = json.loads(messages[-1].text)
    mail = {
        "subject": f"{asked['품목명']} 견적 요청드립니다",
        "greeting": f"{asked['업체 이름']} 담당자님, 안녕하세요. 아래 품목의 견적을 요청드립니다.",
        "closing": "검토 부탁드립니다. 감사합니다.",
    }
    return AIMessage(content=json.dumps(mail, ensure_ascii=False))


class SavedMails(dict):
    """Stands in for T-14 and keeps the text for the lab's own cards."""

    async def request(self, scope, method, path, *, payload):
        self[payload["rfqVendorId"]] = {k: payload[k] for k in ("subject", "body")}
        return {"data": {"draftId": payload["rfqVendorId"]}}


async def draft_rfq(session, vendors, mode):
    """The mail, or the reason there is none, per vendor code."""
    model = paid_model()[1] if mode == "anthropic" else FixedChatModel(reply=mock_mail)
    scope = RunContext(
        tenant_id="demo",
        actor_id="local-buyer",
        agent_id="quotation",
        stage="RFQ",
        task_run_id=uuid4().hex,
        trace_id=uuid4().hex,
        purchase_request_id="pr-demo",
        purchase_request_line_id="line-10",
    )
    p = session["purchase"]
    snapshot = {
        "itemName": p["item"],
        "erpItemCode": "ITEM-001",
        "specs": {"specList": [{"specName": "재질·크기", "categorical": p["spec"]}]},
        "qty": p["qty"],
        "uom": "EA",
        "requestedDeliveryDate": p["due"],
    }
    rfqs = {
        code: {
            "snapshot": snapshot,
            "vendors": [
                {"rfqVendorId": code, "vendorName": name, "replyDeadline": "2027-01-08T09:00:00Z"}
            ],
        }
        for code, name in vendors.items()
    }
    saved = SavedMails()
    drafts = await draft_mails(writer(model), saved, scope, rfqs)
    return {d.rfq_vendor_id: saved[d.rfq_vendor_id] if d.draft_id else d.reason for d in drafts}


# The lambda looks draft_rfq up per call, so tests can replace it.
install_lab(app, run_session, lambda: local_tools() is not None, lambda *a: draft_rfq(*a))
