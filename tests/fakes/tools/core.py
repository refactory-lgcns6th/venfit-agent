"""Local-only execution grants. Service tokens and user credentials are never accepted."""

import json
import sqlite3
from dataclasses import dataclass, field
from threading import Lock
from typing import Annotated, NoReturn

from fastapi import Depends, HTTPException, Request

from venfit_agent.roles import AGENTS

AS_OF = "2026-12-23T01:00:00Z"
# Additional callers include code-only operations. This never expands LLM permissions.
CODE_TOOLS = {
    "intake": {"T-03"},
    "recommendation": {"T-10", "T-13", "T-34"},
    "metadata": {"T-30"},
    "quotation": {"T-14", "T-16", "T-17", "T-34"},
    "negotiation": {"T-14", "T-18", "T-20", "T-34"},
    "event": {"T-16", "T-31"},
    "handoff": {"T-09", "T-21", "T-22", "T-28", "T-34"},
    "harness": {"T-24", "T-33"},
}
# A chat may call these before it has a target, so the header can be left out.
NO_LINE = {
    ("intake", "T-02"),
    ("intake", "T-03"),
    ("requester", "T-05"),
    ("requester", "T-23"),
    ("buyer", "T-23"),
}
NO_PR = {"T-02", "T-23"}


def callers(tool, method):
    """Agents allowed to call one tool operation. Swagger lists the same set."""
    if tool == "T-17" and method == "GET":
        return {"quotation", "negotiation", "handoff"}
    return {k for k, role in AGENTS.items() if tool in role.read_tools} | {
        k for k, tools in CODE_TOOLS.items() if tool in tools
    }


def fail(status: int, code: str) -> NoReturn:
    raise HTTPException(status, code)


@dataclass
class Session:
    db: sqlite3.Connection
    agent: str = "buyer"
    pr: str = "pr-demo"
    line: str = "line-10"
    run: str = "run-demo"
    scenario: str = "partial"
    lock: Lock = field(default_factory=Lock)
    closing: bool = False

    def run_sql(self, sql, values):
        with self.lock:
            if self.closing:
                raise sqlite3.ProgrammingError("닫는 중인 연결")
            return self.db.execute(sql, values).fetchall()

    def get(self, kind, key, default=None):
        rows = self.run_sql("SELECT doc FROM demo WHERE kind=? AND id=?", (kind, key))
        return json.loads(rows[0][0]) if rows else default

    def require(self, kind, key):
        value = self.get(kind, key)
        if value is None:
            fail(404, "NOT_FOUND")
        return value

    def put(self, kind, key, value):
        self.run_sql(
            "INSERT OR REPLACE INTO demo(kind,id,doc) VALUES (?,?,?)",
            (kind, key, json.dumps(value, ensure_ascii=False, allow_nan=False)),
        )

    def all(self, kind):
        return [
            json.loads(row[0])
            for row in self.run_sql("SELECT doc FROM demo WHERE kind=? ORDER BY rowid", (kind,))
        ]

    def authorize(self, request: Request):
        tool = request.scope["route"].name
        stage = request.headers.get("X-Stage")
        if (
            not self.run
            or not stage
            or not (self.pr or tool in NO_PR)
            or not (self.line or (self.agent, tool) in NO_LINE)
        ):
            fail(422, "VALIDATION_FAILED")
        if self.agent not in callers(tool, request.method) or stage != "DEMO":
            fail(403, "ACTION_NOT_ALLOWED")
        grant = self.require("grant", self.run)
        # Leaving a header out never skips the check of the target linked to the run.
        pr, line = self.pr or grant["pr"], self.line or grant["line"]
        params = request.path_params
        if (
            self.scenario == "revoked"
            or grant["line"] != line
            or grant["pr"] != pr
            or params.get("taskRunId", self.run) != self.run
            or params.get("purchaseRequestId", pr) != pr
            or params.get("purchaseRequestLineId", line) != line
            or self.agent in {"requester", "intake"}
            and not self.require("pr", pr)["own"]
        ):
            fail(404, "NOT_FOUND")
        if tool != "T-34" and self.get("finished", self.run):
            fail(403, "ACTION_NOT_ALLOWED")
        if self.scenario == "unavailable":
            fail(503, "POLICY_UNAVAILABLE")


def session(request: Request):
    h = request.headers
    agent = h.get("X-Agent-Id", "")
    token = h.get("Authorization", "")
    if not token.startswith("Bearer local-only-"):
        fail(401, "AUTH_REQUIRED")
    if not agent:
        fail(422, "VALIDATION_FAILED")
    if token != "Bearer local-only-" + agent:
        fail(403, "ACTION_NOT_ALLOWED")
    db = sqlite3.connect(request.app.state.path, check_same_thread=False)
    ctx = Session(
        db,
        agent,
        h.get("X-Pr-Id", ""),
        h.get("X-Pr-Line-Id", ""),
        h.get("X-Run-Id", ""),
        h.get("X-Demo-Scenario", "partial"),
    )
    try:
        # Reserve the write lock before reading versions, quotas and idempotency records.
        db.execute("BEGIN IMMEDIATE" if request.method != "GET" else "BEGIN")
        ctx.authorize(request)
        yield ctx
        db.commit()
    finally:
        # 취소된 요청의 스레드가 아직 조회 중일 수 있다. 조회 중에 닫으면 파이썬이 비정상 종료된다.
        # 확정하지 않은 저장은 닫을 때 버려진다. 따로 되돌리면 그 뒤의 저장이 남을 수 있다.
        ctx.closing = True
        with ctx.lock:
            db.close()


Context = Annotated[Session, Depends(session, scope="function")]
