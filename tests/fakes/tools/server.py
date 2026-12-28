"""Opt-in, loopback-only backend for the development harness."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import budget, purchasing, quotes, vendors
from .core import AS_OF, Session
from .docs import HEALTH, describe
from .seed import seed

DB = Path(__file__).resolve().parents[3] / ".venfit-demo.sqlite3"
PREFIX = "/tools/v1"


def headers(agent, *, line="line-10", pr="pr-demo", run=None, stage="DEMO"):
    return {
        "Authorization": "Bearer local-only-" + agent,
        "X-Agent-Id": agent,
        "X-Pr-Id": pr,
        "X-Pr-Line-Id": line,
        "X-Stage": stage,
        "X-Run-Id": run or ("run-demo" if line == "line-10" else "run-" + line),
    }


def initialize(path, reset=False):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        ctx = Session(db)
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables:
            if tables != {"demo"} or ctx.get("config", "version") is None:
                raise ValueError("별도의 벤핏 더미 DB 경로를 지정하세요.")
            if not reset:
                return
            db.execute("DELETE FROM demo")
        else:
            db.execute(
                "CREATE TABLE demo(kind TEXT,id TEXT,doc TEXT NOT NULL,PRIMARY KEY(kind,id))"
            )
        seed(ctx)
        vendors.seed(ctx)


class Envelope(JSONResponse):
    def render(self, content):
        meta = {"asOf": AS_OF, "nextCursor": None, "partial": False, "failedSources": []}
        if isinstance(content, dict) and "meta" in content:
            meta.update(content.pop("meta"))
            content = content.get("data", content)
        return super().render({"data": content, "meta": meta})


def create_app(path=DB, *, reset=False):
    initialize(path, reset)
    app = FastAPI(
        title="Ven:Fit local tools",
        swagger_ui_parameters={"persistAuthorization": True},
        default_response_class=Envelope,
        generate_unique_id_function=lambda route: route.name + "_" + route.endpoint.__name__,
    )
    app.state.path = path
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )

    @app.middleware("http")
    async def trace(request: Request, call_next):
        request.state.trace = uuid4().hex
        response = await call_next(request)
        response.headers["X-Trace-Id"] = request.state.trace
        return response

    @app.exception_handler(HTTPException)
    @app.exception_handler(RequestValidationError)
    async def error(request, exc):
        status, code = (
            (exc.status_code, exc.detail)
            if isinstance(exc, HTTPException)
            else (422, "VALIDATION_FAILED")
        )
        return JSONResponse(
            {
                "error": {
                    "code": code,
                    "message": "로컬 도구 요청을 처리할 수 없습니다.",
                    "details": [],
                    "traceId": request.state.trace,
                }
            },
            status_code=status,
        )

    @app.get("/healthz", tags=[HEALTH], summary="서버가 살아 있는지 확인")
    def health():
        return {"status": "ok"}

    @app.get("/readyz", tags=[HEALTH], summary="합성 데이터가 준비됐는지 확인")
    def ready():
        with closing(sqlite3.connect(path)) as db:
            return {"version": Session(db).require("config", "version")}

    for module in (budget, purchasing, quotes, vendors):
        app.include_router(module.router, prefix=PREFIX)

    build = app.openapi

    def openapi():
        if not app.openapi_schema:
            describe(build())  # build() caches the schema it returns, so edit it in place.
        return app.openapi_schema

    app.openapi = openapi
    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="로컬 더미 업무 DB를 초기화하고 종료")
    parser.add_argument("--port", type=int, default=18081)
    args = parser.parse_args()
    if args.reset:
        initialize(DB, True)
        return
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
