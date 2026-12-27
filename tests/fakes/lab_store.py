"""Local synthetic chat history. Never shares a DB with tools or the paid ledger."""

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from .backend import FIXTURES

USERS = json.loads((FIXTURES / "chat_users.json").read_text(encoding="utf-8"))
DB = Path(__file__).resolve().parents[2] / ".venfit-chat.sqlite3"
STALE = "대화가 변경됐습니다. 최신 내용을 확인한 뒤 다시 시도해 주세요."
SUMMARY = (
    "id",
    "title",
    "updatedAt",
    "notice",
    "noticeText",
    "prKey",
    "archived",
    "recommendation",
    "hold",
    "stage",
    "revision",
    "canSample",
    "sample",
)


def now():
    return datetime.now(UTC).isoformat()


def summary(session):
    item = {k: session[k] for k in SUMMARY if k in session}
    if item["sample"]:
        item["title"] += " · " + session["id"][:5]
    return item


def public(session):
    return summary(session) | {k: session.get(k, []) for k in ("messages", "work", "targets")}


def permitted(user, line):
    # Reading a saved session must never replay a business tool.
    policy = json.loads((FIXTURES / "tool_permissions.json").read_text(encoding="utf-8"))
    role = user["role"]
    if not policy["running"] or role not in policy["actors"].get("local-" + role, {}):
        return False
    return not line or (role == "buyer" and policy["lines"].get(line) == "pr-demo")


@contextmanager
def connection():
    with closing(sqlite3.connect(os.getenv("VENFIT_CHAT_DB", DB))) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, owner TEXT NOT NULL, "
            "revision INTEGER NOT NULL, state TEXT NOT NULL, initial TEXT, archived INTEGER DEFAULT 0)"
        )
        yield db


def insert(session):
    if not permitted(session["user"], session.get("line")):
        raise HTTPException(403, "대화를 만들 권한이 없습니다.")
    session.update(id=uuid4().hex, revision=0, updatedAt=now(), archived=False, canSample=False)
    state = json.dumps(session, ensure_ascii=False)
    with connection() as db:
        db.execute(
            "INSERT INTO chats(id,owner,revision,state,initial) VALUES (?,?,0,?,?)",
            (session["id"], session["user"]["id"], state, state if session["sample"] else None),
        )
    return public(session)


def get(user, sid, revision=None, *, reset=False):
    with connection() as db:
        row = db.execute(
            "SELECT state,initial,revision,archived FROM chats WHERE id=? AND owner=?",
            (sid, user["id"]),
        ).fetchone()
    if not row:
        raise HTTPException(404, "대화를 찾을 수 없습니다.")
    state, initial, current, archived = row
    if reset and not initial:
        raise HTTPException(409, "샘플 대화만 초기화할 수 있습니다.")
    if revision is not None and revision != current:
        raise HTTPException(409, STALE)
    session = json.loads(initial if reset else state)
    if not permitted(user, session.get("line")):
        raise HTTPException(403, "대화를 열 권한이 없습니다.")
    session.update(user=user, revision=current, archived=bool(archived))
    return session


def sessions(user):
    with connection() as db:
        rows = db.execute("SELECT state,archived FROM chats WHERE owner=?", (user["id"],))
        items = []
        for state, archived in rows:
            s = json.loads(state)
            if permitted(user, s.get("line")):
                items.append(summary(s) | {"archived": bool(archived)})
    return sorted(items, key=lambda item: item["updatedAt"], reverse=True)


def archive(session, archived):
    with connection() as db:
        db.execute(
            "UPDATE chats SET archived=? WHERE id=? AND owner=?",
            (archived, session["id"], session["user"]["id"]),
        )
    return summary(session) | {"archived": archived}


def save(session):
    # No transaction across a model call. A reset or another action may win in between.
    if not permitted(session["user"], session.get("line")):
        raise HTTPException(403, "대화 권한이 변경됐습니다.")
    rev = session["revision"]
    session.update(revision=rev + 1, updatedAt=now())
    with connection() as db:
        changed = db.execute(
            "UPDATE chats SET state=?,revision=revision+1 WHERE id=? AND owner=? AND revision=?",
            (json.dumps(session, ensure_ascii=False), session["id"], session["user"]["id"], rev),
        )
        if not changed.rowcount:
            raise HTTPException(409, STALE)
    return public(session)
