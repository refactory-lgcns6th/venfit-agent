"""Same-origin mockup protocol for tests.local_chat only."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import contextmanager, suppress
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from venfit_agent.harness.progress import observe

from . import lab_store as store
from . import lab_workflow as workflow
from .lab_turn import converse, message

PATH = "/sessions/{sid}"
PROGRESS = {
    "T-05": "구매요청 상태 확인",
    "T-06": "오늘 할 일 조회",
    "T-08": "거래 실적 조회",
    "T-09": "업체 정보 확인",
    "T-10": "업체 근거 수집 예약",
    "T-11": "웹 검색",
    "T-12": "웹 페이지 읽기",
    "T-23": "이전 대화 조회",
    "T-26": "품목 기록 조회",
    "T-28": "저장된 추천 조회",
    "T-30": "수집 근거 저장",
}


class Revision(BaseModel, extra="forbid"):
    revision: int = Field(strict=True, ge=0)


class Paid(Revision):
    mode: Literal["mock", "anthropic"] = "mock"
    confirmed: bool = Field(default=False, strict=True)


class Send(Paid, str_strip_whitespace=True):
    text: str = Field(min_length=1, max_length=2000)


class Action(Paid):
    cardId: str
    action: str
    payload: dict | None = None


class Reply(Revision):
    targetId: str
    subject: str = Field(min_length=1, max_length=300)
    body: str = Field(min_length=1, max_length=20000)


class Archive(BaseModel, extra="forbid"):
    archived: bool


def same_origin(request: Request):
    if request.headers.get("origin") != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "로컬 채팅 화면에서 요청해 주세요.")


async def account(request: Request):
    if request.method != "GET" or request.headers.get("origin"):
        same_origin(request)
    for user in store.USERS:
        if user["id"] == request.headers.get("X-Venfit-User") and store.permitted(user, None):
            return user
    raise HTTPException(401, "테스트 계정을 선택해 주세요.")


User = Annotated[dict, Depends(account)]


def event(event_type, **data):
    return json.dumps({"type": event_type, **data}, ensure_ascii=False) + "\n"


def changes(session, offset):
    for msg in session["messages"][offset:]:
        yield event("message", message=msg)
    yield event("session", session=store.summary(session))
    yield event("done")


def stream(events):
    return StreamingResponse(
        events,
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


async def answer(session, body, run, http) -> AsyncIterator[str]:
    msg = message("user", body.text)
    if not session["messages"]:
        session["title"] = body.text[:42]
    session["messages"].append(msg)
    offset = len(session["messages"])
    yield event("message", message=msg)
    queue = asyncio.Queue()
    trace = []

    async def generate():
        try:
            if session["sample"]:
                workflow.respond(session, body.text)
            else:
                with observe(queue.put_nowait):
                    await converse(session, body.text, body.mode, run, http)
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(generate())
    try:
        while (progress := await queue.get()) is not None:
            label = PROGRESS.get(progress["name"], "답변 준비")
            if progress["state"] == "start":
                yield event("status", text=label + " 중")
            else:
                trace.append({"text": label, "ms": progress["ms"], "state": progress["state"]})
            yield event("progress", **progress)
        await task
        if trace:
            session["messages"][-1]["trace"] = trace
        store.save(session)
    except HTTPException as exc:
        yield event("error", text=exc.detail)
    except ValueError as exc:
        if session["sample"]:
            yield event("error", text=str(exc))
        else:
            yield event("error", text="로컬 실행 설정을 확인해 주세요.")
    except Exception:
        # Exception text may contain provider or tool input.
        yield event("error", text="응답을 처리하지 못했습니다. 대화를 다시 확인해 주세요.")
    else:
        for line in changes(session, offset):
            yield line
    finally:
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


async def write_mails(session, offset, mode, draft_rfq) -> AsyncIterator[str]:
    # Runs inside the stream, so a closed connection also cancels the model.
    yield event("status", text="견적요청 메일 작성 중")
    try:
        vendors = {c["code"]: c["vendor"] for c in workflow.unwritten(session)}
        workflow.fill(session, await draft_rfq(session, vendors, mode))
        store.save(session)
    except HTTPException as exc:
        yield event("error", text=exc.detail)
    else:
        for line in changes(session, offset):
            yield line


def apply(operation, *args):
    try:
        operation(*args)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


def install_lab(app, run, http_enabled, draft_rfq):
    router = APIRouter(prefix="/api")
    busy = set()

    @contextmanager
    def claim(*key):
        if key in busy:
            raise HTTPException(409, "이미 실행 중인 대화입니다.")
        busy.add(key)
        try:
            yield
        finally:
            busy.discard(key)

    @app.exception_handler(HTTPException)
    async def error(request, exc):
        key = "error" if request.url.path.startswith("/api/") else "detail"
        return JSONResponse({key: exc.detail}, status_code=exc.status_code)

    @router.get("/users")
    async def users():
        return store.USERS

    @router.get("/home")
    async def home(user: User):
        buyer = user["role"] == "buyer"
        chips = (
            ["오늘 할 일 보여줘", "10번 품목 기록 보여줘", "견적 요청 준비해줘"]
            if buyer
            else [
                "볼트 10개 구매 요청",
                "볼트 10개 구매 요청하고 설치도 해줘",
                "모터 건 상태 알려줘",
            ]
        )
        items = [
            dict(
                title=s["title"],
                sub=s.get("noticeText") or "대화 이어가기",
                action="열기",
                send="#/c/" + s["id"],
                sessionId=s["id"],
            )
            for s in store.sessions(user)
            if not s["archived"] and s["title"] != "새 대화"
        ][:5]
        if not items:
            items = [
                dict(title=chips[0], sub="합성 데이터로 시작하기", action="시작", send=chips[0])
            ]
        return dict(
            user=user,
            greeting=user["name"] + " 님, 어떤 일을 도와드릴까요?",
            items=items,
            chips=chips,
            erpOk=True,
            llmOk=True,
        )

    @router.get("/sessions")
    async def sessions(user: User):
        return store.sessions(user)

    @router.post("/sessions")
    async def create(user: User):
        return store.insert(
            dict(user=user, title="새 대화", sample=False, messages=[], work=[], targets=[])
        )

    @router.get(PATH)
    async def session(user: User, sid: str):
        return store.public(store.get(user, sid))

    @router.post(PATH + "/archive")
    async def archive(user: User, sid: str, body: Archive):
        return store.archive(store.get(user, sid), body.archived)

    async def running_turn(user: User, sid: str, body: Send):
        s = store.get(user, sid, body.revision)
        if body.mode == "anthropic" and (not body.confirmed or s["sample"]):
            raise HTTPException(400, "원본 대화에서 유료 모델 사용을 먼저 확인해 주세요.")
        http = False if s["sample"] else http_enabled()
        with claim(sid, body.revision):
            yield answer(s, body, run, http)

    @router.post(PATH + "/messages")
    async def send(events: Annotated[AsyncIterator[str], Depends(running_turn)]):
        return stream(events)

    @router.post(PATH + "/sample")
    async def sample(user: User, sid: str, body: Revision):
        s = store.get(user, sid, body.revision)
        if not s["canSample"]:
            raise HTTPException(409, "미연결 기능에서만 샘플을 만들 수 있습니다.")
        if s["sample"]:
            apply(workflow.sample_quotes, s)
        else:
            s["sample"] = True
            apply(workflow.start, s, s["messages"][-2]["text"])
        return store.insert(s)

    @router.post(PATH + "/reset")
    async def reset(user: User, sid: str, body: Revision):
        return store.save(store.get(user, sid, body.revision, reset=True))

    async def running_act(user: User, sid: str, body: Action):
        s = store.get(user, sid, body.revision)
        if body.mode == "anthropic" and not body.confirmed:
            raise HTTPException(400, "유료 모델 사용을 먼저 확인해 주세요.")
        offset = len(s["messages"])
        apply(workflow.act, s, body.cardId, body.action, body.payload or {})
        if workflow.unwritten(s):
            with claim(sid, body.revision):
                yield write_mails(s, offset, body.mode, draft_rfq)
        else:
            store.save(s)
            yield changes(s, offset)

    @router.post(PATH + "/act")
    async def act(events: Annotated[AsyncIterator[str], Depends(running_act)]):
        return stream(events)

    @router.post(PATH + "/reply")
    async def reply(user: User, sid: str, body: Reply):
        s = store.get(user, sid, body.revision)
        apply(workflow.reply, s, body.targetId, body.subject, body.body)
        return store.save(s)

    app.include_router(router)
