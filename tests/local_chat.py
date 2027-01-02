"""Loopback-only manual checks. This app is separate from venfit_agent.main."""

import json
import os
import re
from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import partial
from itertools import groupby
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
    _answer,
    install_chat,
    resolve_chat,
)
from venfit_agent.consent import splitter
from venfit_agent.harness import ExecutionHarness, RunContext, RunResult
from venfit_agent.harness.model import LocalModelConfigError, local_anthropic_model
from venfit_agent.harness.permissions import RunStoppedError, role_permissions
from venfit_agent.harness.progress import collect_content
from venfit_agent.harness.state import ToolError
from venfit_agent.intent import classifier, classify
from venfit_agent.orchestration import AgentGraph
from venfit_agent.requester import ROUTES, SHARES, run_turn
from venfit_agent.roles import AGENTS
from venfit_agent.service import ApiError, Bearer, install_errors
from venfit_agent.tools import negotiation_mail, web_evidence
from venfit_agent.tools.rfq_mail import draft_mails, no_draft, writer
from venfit_agent.tools.web_evidence import SPEC, Listing, collect, researcher

from .fakes.backend import FakeBackend, FakePermissions, FakeReservations
from .fakes.chat import FixedChatModel
from .fakes.http_tools import LOOKUPS, HttpTools, summary
from .fakes.lab import install_lab, same_origin
from .fakes.lab_turn import CATALOG, asks_definition, requester_lookup, requests_write
from .fakes.lab_workflow import unwritten
from .fakes.metered import metered
from .fakes.phoenix import local_phoenix, span_name

app = FastAPI(openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
reservations = FakeReservations()
# "육각볼트"를 "볼트"로 읽지 않게 긴 이름부터 찾는다.
ITEMS = "|".join(sorted((name for name, _, _ in CATALOG["items"]), key=len, reverse=True))
SERVICE = re.compile(r"(?:설치|수리|용역|외주)\S*(?:\s해\s?줘)?")
LINE = re.compile(r"(?<!\d)10\s*(?:번|행)|\bline-10\b", re.IGNORECASE)
COLLECT = re.compile(r"(?:근거|규격)\S*\s?(?:수집|찾아)")
SPECS = ("재질", "최고 사용 압력")
COLLECTED = (SPEC, *web_evidence.ITEMS.values())
LISTINGS = [
    Listing("vendor-1", "가온정밀", "볼 밸브 VV-100", "listing_item:1", SPECS, COLLECTED),
    Listing("vendor-2", "나래기공", "볼 밸브 NV-20", "listing_item:2", SPECS, COLLECTED),
]
ITEM_NAMES = {SPEC: "규격"} | {code: name for name, code in web_evidence.ITEMS.items()}
REASONS = {
    "NOT_TRIED": "조사하지 못함",
    "NO_RESULT": "찾은 값 없음",
    "ACCESS_BLOCKED": "페이지를 열지 못함",
    "AMBIGUOUS": "업체나 상품을 하나로 정하지 못함",
    "SEARCH_ERROR": "검색 장애",
    "CONFLICT": "출처마다 값이 다름",
    "LIMIT_REACHED": "조사 한도 도달",
}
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
        if COLLECT.search(question) and LINE.search(question):
            return "COLLECT"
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
    role = messages[0].text.splitlines()[0]
    if role == AGENTS["requester"].name:
        return requester_reply(messages)
    if isinstance(last, ToolMessage):
        if http and last.name != "T-06":
            return AIMessage(content=summary(last.name, json.loads(last.text)))
        if last.name == "T-26":
            return AIMessage(content=last.text)
        return AIMessage(content=briefing_text(json.loads(last.text)))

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


def requester_reply(messages) -> AIMessage:
    """말에 나온 PR 번호와 품목명으로 T-05를 조회하고, 받은 상태를 그대로 답한다."""
    prompt, text = messages[0].text, messages[1].text
    found = [json.loads(m.text) for m in messages if isinstance(m, ToolMessage)]
    if found:
        states = [summary("T-05", data) for data in found if data.get("status")]
        return AIMessage(content="\n".join(states) or "조회한 구매요청이 없습니다.")
    # 섞인 말에서는 이번 경로가 맡은 부분이 지시문에 적혀 있다.
    share = "다음 부분만 처리" in prompt
    if SHARES["STATUS"] in prompt if share else requester_lookup(text.replace(" ", "")):
        return status_calls(prompt, text)
    if SERVICE.search(text):
        return AIMessage(content="설치, 수리, 외주 같은 용역은 접수하지 않습니다.")
    return AIMessage(content="요청자 모드에서는 ‘볼트 10개 구매 요청’을 입력해 보세요.")


def status_calls(prompt: str, text: str) -> AIMessage:
    again = re.search(r"이번에 답할 구매요청은 (.+?)이다", prompt)
    searches = [{"erp_pr_no": no} for no in re.findall(r"PR-\d+", again[1] if again else text)]
    if not again:
        # "볼트 10개"처럼 수량이 붙은 품목은 새로 사 달라는 말이라 찾지 않는다.
        searches += [{"item_name": n} for n in re.findall(rf"({ITEMS})(?!\s*\d)", text)]
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "T-05", "args": args, "id": f"demo-{i}"}
            for i, args in enumerate(searches or [{}])
        ],
    )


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


def mock_research(messages) -> AIMessage:
    """검색에서 나온 업체의 페이지를 모두 읽고, 찾을 이름으로 시작하는 줄을 옮긴다."""
    asked, last = json.loads(messages[1].text), messages[-1]
    if not isinstance(last, ToolMessage):
        calls = [{"name": "T-11", "args": {"query": f"{asked['업체']} {asked['상품']}"}}]
    elif last.name == "T-11":
        hits = json.loads(last.text)["results"]
        calls = [
            {"name": "T-12", "args": {"url": hit["url"]}}
            for hit in hits
            if asked["업체"] in hit["snippet"]
        ]
    else:
        calls = []
    if calls:
        return AIMessage(content="", tool_calls=[call | {"id": uuid4().hex} for call in calls])
    urls = {
        call["id"]: call["args"].get("url")
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    }
    rows = [
        (name, {"value": value.strip(), "url": urls[message.tool_call_id], "snippet": line})
        for message in messages
        if isinstance(message, ToolMessage) and message.name == "T-12"
        for line in message.text.splitlines()
        for name, colon, value in [line.partition(":")]
        if colon
    ]
    items = {"재질": "소재", "적용 분야": "적용 분야", "제조사": "공급 형태"}
    answer = {
        "specs": [{"specName": n} | row for n, row in rows if n in asked.get("찾을 규격", ())],
        "items": [
            {"item": items[n]} | row
            for n, row in rows
            if items.get(n) in asked.get("찾을 항목", ())
        ],
        "ambiguous": False,
    }
    return AIMessage(json.dumps(answer, ensure_ascii=False))


async def run_collect(execution: ChatExecution, model, backend) -> RunResult:
    """제품의 수집 함수를 합성 상품 두 개로 실행한다. 업체 추천에는 아직 연결하지 않았다."""
    client = backend.collector_client()
    if model:
        model.history = []  # 수집 에이전트는 앞선 대화를 받지 않는다.
    harness = researcher(model or FixedChatModel(reply=mock_research), client, role_permissions)
    try:
        found = await collect(harness, client, execution.scope, LISTINGS)
    except (RunStoppedError, ToolError) as exc:
        reason = exc.code if isinstance(exc, ToolError) else str(exc)
        return RunResult(execution.scope, "FAILED", (), (), reason=reason or "TOOL_ERROR")
    lines = [
        f"근거 수집 {found.call_no}회째입니다. 남은 횟수는 {found.calls_remaining}회입니다."
        if found.call_no
        else "새로 조사한 상품이 없습니다."
    ]
    for listing, results in groupby(found.results, key=lambda result: result.listing):
        lines.append(f"• {listing.vendor_name} {listing.item_name}")
        for result in results:
            name = ITEM_NAMES[result.item]
            if not (evidence := result.evidence):
                lines.append(f"  {name} 미확인: {REASONS[result.reason]}")
            elif result.item == SPEC:
                lines += [f"  {spec}: {value}" for spec, value in evidence.values.items()]
            else:
                lines.append(f"  {name}: {', '.join(evidence.values.values())}")
            if evidence:
                lines.append(f"    출처: {evidence.url}")
            if not result.saved and found.call_no:
                lines.append("    저장되지 않음")
    return RunResult(
        execution.scope,
        "DONE",
        found.calls,
        (),
        answer="\n".join(lines),
        path=("recommendation", "metadata"),
    )


def mock_execution(
    turn: ChatTurn, model=None, *, backend=None, prompt=PROMPT, vendor_id=None
) -> ChatExecution:
    # Turn permissions are rebuilt even for a restored conversation.
    buyer = turn.channel == "BUYER"
    intent = buyer_intent(turn.text, backend is not None) if buyer else "GENERAL"
    line = intent in {"HISTORY", "LINE_TASK", "COLLECT", "T-05", "T-08", "T-09", "T-28"} and bool(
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
    if intent == "BRIEFING":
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
    if backend:
        tools_api = backend.tools(vendor_id) if buyer else backend.requester_tools()
    else:
        tools_api = FakeBackend().tools()
    harness = ExecutionHarness(
        model,
        tools_api,
        lookup_permissions=permissions,
        # 요청자는 제품 서버처럼 역할별 지시문만 쓴다.
        system_prompt=prompt if buyer else "",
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


def ordered_lines(text: str) -> list[re.Match]:
    return list(re.finditer(rf"({ITEMS})\s*(\d+)\s*(개|대|장|m)", text))


def mock_intents(messages) -> AIMessage:
    said = json.loads(messages[-1].text)["요청자의 말"]
    text = said.replace(" ", "")
    intents = []
    if asks_definition(text):
        intents.append("GENERAL")
    else:
        if status := requester_lookup(text):
            intents.append("STATUS")
        # "내 구매 요청 상태 조회"는 새로 사 달라는 말이 아니다.
        if "구매요청" in text and (not status or ordered_lines(said)):
            intents.append("NEW_REQUEST")
        elif "보완" in text and not status:
            intents.append("DRAFT_UPDATE")
        if SERVICE.search(said):
            intents.append("OUT_OF_SCOPE")
    return AIMessage(content=json.dumps({"intents": intents or ["GENERAL"]}))


def mock_split(messages) -> AIMessage:
    text = messages[-1].text
    lines = [
        {"quotes": [m[0]], "itemName": m[1], "requestedQty": m[2], "requestedUom": m[3]}
        for m in ordered_lines(text)
    ]
    excluded = [m[0] for m in SERVICE.finditer(text)]
    split = {"lines": lines, "excluded": excluded, "registeredChanges": []}
    return AIMessage(content=json.dumps(split, ensure_ascii=False))


def mock_requester(turn: ChatTurn, model=None, *, backend=None) -> RequesterExecution:
    execution = mock_execution(turn, model, backend=backend)
    return RequesterExecution(
        scope=execution.scope,
        graph=execution.graph,
        classifier=classifier(model or FixedChatModel(reply=mock_intents)),
        splitter=splitter(model or FixedChatModel(reply=mock_split)),
    )


async def run_requester(execution: RequesterExecution, text: str) -> tuple[list[str], RunResult]:
    """제품 채팅과 같은 순서로 실행하고, 화면에 보여 줄 결과 하나로 합친다."""
    scope, graph = execution.scope, execution.graph
    # shortcut: 로컬에는 저장한 초안이 없다. T-03으로 초안을 저장하면 버전을 읽는다.
    draft = {"has_draft": False}
    intents, classified = await classify(execution.classifier, scope, text, **draft)
    results = [classified]
    if intents:
        turn = run_turn(graph, scope, text, intents, splitter=execution.splitter, **draft)
        results = [result async for result in turn]
    runs = [classified, *results] if intents else results
    failed = next((r for r in results if r.status != "DONE"), results[0])
    return intents, replace(
        failed,
        answer="\n\n".join(map(_answer, results)),
        reason=", ".join(dict.fromkeys(r.reason for r in results if r.reason)) or None,
        calls=tuple(call for run in runs for call in run.calls),
        steps=tuple(step for run in runs for step in run.steps),
        artifacts=tuple(item for result in results for item in result.artifacts),
        path=tuple(dict.fromkeys(agent for run in runs for agent in run.path)),
    )


def resolve_mock_chat(turn: ChatTurn, credentials: Bearer) -> ChatExecution | RequesterExecution:
    if not credentials or credentials.credentials != "local-mock":
        raise ApiError(401, "AUTH_REQUIRED", "로컬 테스트용 인증값을 확인해 주세요.")
    if turn.channel == "REQUESTER":
        return mock_requester(turn, backend=local_tools())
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
        # 요청자 채팅은 제품처럼 이번 말만 전달한다.
        if session and question.channel == "BUYER":
            model.history = [
                (HumanMessage if m["role"] == "user" else AIMessage)(content=m["text"])
                for m in session["messages"][:-1]
                if m["role"] in {"user", "assistant"} and m["text"]
            ]
    buyer = question.channel == "BUYER"
    turn = ChatTurn(
        taskRunId=uuid4().hex,
        conversationId=session["id"] if session else uuid4().hex,
        turnId=uuid4().hex,
        channel=question.channel,
        text=question.text,
        # 요청자 대화에는 백엔드가 만든 빈 초안(버전 1)이 연결돼 있다.
        **({} if buyer else {"purchaseRequestId": "pr-demo", "draftVersionNo": 1}),
    )
    if buyer:
        execution = mock_execution(turn, model, backend=backend, vendor_id=vendor_id)
        intent, allowed = execution.intent_kind, execution.allowed_tools
    else:
        execution = mock_requester(turn, model, backend=backend)
    phoenix = local_phoenix()
    # Only this function and turn_eval opt in. The R-01 route never collects content.
    with collect_content() if phoenix else nullcontext() as content:
        start = time_ns()
        if buyer and intent == "COLLECT":
            result = await run_collect(execution, model, backend)
        elif buyer:
            result = await execution.run(turn.text)
        else:
            intents, result = await run_requester(execution, turn.text)
            intent = ", ".join(intents)
            tools = ROUTES["STATUS"][0] if "STATUS" in intents else ()
            allowed = execution.graph.harness.policy.candidates(execution.scope, tools)
        end = time_ns()
    calls = [call_row(c, model) for c in result.calls]

    def total(key):
        values = [c[key] for c in calls if c["name"] == "model"]
        return sum(values) if values and None not in values else None

    usage = dict(
        inputTokens=total("input_tokens"),
        outputTokens=total("output_tokens"),
        costUsd=total("cost_usd"),
        intent=intent,
        allowedTools=sorted(allowed),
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


def mock_negotiation(messages):
    asked = json.loads(messages[-1].text)
    mail = {
        "subject": f"{asked['품목명']} 거래 조건 협의 요청드립니다",
        "greeting": f"{asked['업체 이름']} 담당자님, 안녕하세요. 견적을 보내 주셔서 감사합니다. "
        "아래 조건의 협의를 요청드립니다.",
        "closing": "검토 부탁드립니다. 감사합니다.",
    }
    return AIMessage(content=json.dumps(mail, ensure_ascii=False))


class SavedMails(dict):
    """Stands in for T-14 and keeps the text for the lab's own cards. reads answers each GET."""

    def __init__(self, reads=()):
        self.reads = dict(reads)

    async def request(self, scope, method, path, *, payload=None):
        if method == "GET":
            return {"data": self.reads[path]}
        self[payload["rfqVendorId"]] = {k: payload[k] for k in ("subject", "body")}
        return {"data": {"draftId": payload["rfqVendorId"]}}


def mail_model(mode, reply):
    return paid_model()[1] if mode == "anthropic" else FixedChatModel(reply=reply)


def mail_scope(agent_id, stage):
    return RunContext(
        tenant_id="demo",
        actor_id="local-buyer",
        agent_id=agent_id,
        stage=stage,
        task_run_id=uuid4().hex,
        trace_id=uuid4().hex,
        purchase_request_id="pr-demo",
        purchase_request_line_id="line-10",
    )


def sample_rfqs(session, vendors):
    """T-35 per vendor code."""
    p = session["purchase"]
    snapshot = {
        "itemName": p["item"],
        "erpItemCode": "ITEM-001",
        "specs": {"specList": [{"specName": "재질·크기", "categorical": p["spec"]}]},
        "qty": p["qty"],
        "uom": "EA",
        "requestedDeliveryDate": p["due"],
    }
    return {
        code: {
            "snapshot": snapshot,
            "vendors": [
                {"rfqVendorId": code, "vendorName": name, "replyDeadline": "2027-01-08T09:00:00Z"}
            ],
        }
        for code, name in vendors.items()
    }


async def draft_rfq(session, vendors, mode):
    """The mail, or the reason there is none, per vendor code."""
    harness = writer(mail_model(mode, mock_mail))
    saved = SavedMails()
    rfqs = sample_rfqs(session, vendors)
    drafts = await draft_mails(harness, saved, mail_scope("quotation", "RFQ"), rfqs)
    return {d.rfq_vendor_id: saved[d.rfq_vendor_id] if d.draft_id else d.reason for d in drafts}


async def draft_negotiation(session, vendors, mode):
    """Like draft_rfq, for the one vendor whose card holds the synthetic target."""
    harness = negotiation_mail.writer(mail_model(mode, mock_negotiation))
    (card,) = unwritten(session)
    code, target = card["code"], card["target"]
    version = {
        "draftVersionId": "target",
        "approvedAt": "2027-01-01T01:00:00Z",
        "targetAmount": target["amount"],
        "targetDeliveryDate": target["due"],
    }
    # The lab never reads an amount from a reply, so the current quote is otherwise unknown.
    current = target["amount"] if target["amountMet"] else None
    row = {"rfqVendorId": code, "finalAmount": current, "inclusion": "INCLUDED"}
    saved = SavedMails(
        {
            "/mail-drafts/draft": {
                "kind": "NEGOTIATION_MAIL",
                "rfqVendorId": code,
                "basisDraftVersionId": "target",
            },
            f"/rfq-vendors/{code}/negotiation-targets": {"versions": [version]},
            f"/rfq-vendors/{code}/rfq": sample_rfqs(session, vendors)[code],
            "/purchase-request-lines/line-10/comparisons": {
                "quoteComparisonId": "comparison",
                "basisQty": session["purchase"]["qty"],
                "rows": [row],
            },
        }
    )
    try:
        await negotiation_mail.draft_negotiation(
            harness,
            saved,
            mail_scope("negotiation", "COMPARE"),
            draft_id="draft",
            target_id="target",
        )
    except Exception as exc:
        return {code: no_draft(code, exc).reason}
    return {code: saved[code]}


async def draft_mail(session, vendors, mode):
    negotiation = unwritten(session)[0]["kind"] == "negotiation"
    return await (draft_negotiation if negotiation else draft_rfq)(session, vendors, mode)


install_lab(app, run_session, lambda: local_tools() is not None, draft_mail)
