"""Loopback-only manual checks. This app is separate from venfit_agent.main."""

import json
import re
from pathlib import Path
from typing import Literal
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from venfit_agent.harness import ExecutionHarness, RunContext
from venfit_agent.harness.model import local_anthropic_model

from .fakes.backend import FakeBackend
from .fakes.chat import FixedChatModel

app = FastAPI(openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
PROMPT = (
    "벤핏 구매 담당자의 로컬 테스트 도우미다. 한국어로 간단히 답한다. "
    "업무 정보는 모의 도구 결과만 근거로 삼는다. 오늘 할 일은 T-06으로 한 번 조회한다. "
    "APPROVAL_PENDING 조회 실패는 승인 대기 건수 미확인으로 표시한다. "
    "T-26은 예시 품목 10번의 기록만 제공한다. 일반 질문에는 도구가 필요 없다. "
    "등록·발송·승인·전송은 할 수 없으며 실행했다고 답하지 않는다."
)


class Question(BaseModel, extra="forbid", str_strip_whitespace=True):
    text: str = Field(min_length=1, max_length=2000)
    mode: Literal["mock", "anthropic"] = "mock"


@app.get("/")
async def index():
    return FileResponse(
        Path(__file__).with_suffix(".html"),
        headers={"X-Frame-Options": "DENY", "Cache-Control": "no-store"},
    )


def mock_reply(messages) -> AIMessage:
    last = messages[-1]
    if isinstance(last, ToolMessage):
        if last.name == "T-26":
            return AIMessage(content=last.text)
        data = json.loads(last.text)
        replies = [item for item in data["groups"]["DUE_TODAY"] if item["type"] == "REPLY_ARRIVED"]
        lines = [f"오늘 확인할 회신 {len(replies)}건이 있습니다."]
        lines.extend(
            f"• {item['purchaseRequestLineId']} · {item['nextAction']}" for item in replies
        )
        if "APPROVAL_PENDING" in data["meta"]["failedSources"]:
            lines.append("승인 대기 목록은 조회에 실패해 건수를 확인할 수 없습니다.")
        return AIMessage(content="\n".join(lines))

    text = last.text.replace(" ", "")
    if any(word in text for word in ("보내", "발송", "전송", "등록해")):
        name = "U-054"  # Verify rejection before dispatch. No send tool is registered.
    elif "기록" in text or "이력" in text:
        if not re.search(r"(?<!\d)10(?!\d)", text):
            return AIMessage(
                content="모의 품목은 10번만 준비되어 있어요. ‘10번 품목 기록 보여줘’라고 입력해 보세요."
            )
        name = "T-26"
    elif any(word in text for word in ("오늘", "할일", "브리핑", "회신", "승인", "업무")):
        name = "T-06"
    else:
        return AIMessage(
            content="모의 모델은 오늘 할 일, 10번 품목 기록, 메일 발송 차단을 테스트할 수 있어요."
        )
    return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": "demo-call"}])


@app.post("/chat")
async def chat(question: Question, request: Request):
    if request.headers.get("origin") != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "로컬 채팅 화면에서 요청해 주세요.")
    if question.mode == "anthropic":
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        try:
            model = local_anthropic_model()
        except ValueError:
            raise HTTPException(
                503, ".env의 Anthropic API 키와 모델 설정을 확인해 주세요."
            ) from None
    else:
        model = FixedChatModel(reply=mock_reply)

    # Each test turn starts without prior messages. Only the synthetic line is accessible.
    line = bool(re.search(r"(?<!\d)10(?!\d)", question.text))
    turn = uuid4().hex
    scope = RunContext(
        tenant_id="demo",
        actor_id="local-buyer",
        agent_id="buyer",
        channel="BUYER",
        task_run_id=turn,
        conversation_id=turn,
        turn_id=turn,
        purchase_request_id="pr-demo" if line else None,
        purchase_request_line_id="line-10" if line else None,
    )
    harness = ExecutionHarness(model, FakeBackend().tools(), system_prompt=PROMPT)
    result = await harness.run(scope, question.text, allowed_tools={"T-06", "T-26"})
    return {
        "status": result.status,
        "answer": result.answer,
        "reason": result.reason,
        "calls": result.calls,
        "artifacts": result.artifacts,
    }
