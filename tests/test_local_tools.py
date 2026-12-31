import asyncio
import sqlite3
from contextlib import closing
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient

from .fakes.tools.core import Context, Session
from .fakes.tools.server import create_app, headers

ROOT = "/tools/v1"
LINE = ROOT + "/purchase-request-lines/line-10"
PR = ROOT + "/purchase-requests/pr-demo"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "demo.sqlite")) as api:
        yield api


def test_catalog_and_seed(client):
    operations = [
        operation
        for path, methods in client.get("/openapi.json").json()["paths"].items()
        if path.startswith(ROOT)
        for operation in methods.values()
    ]
    names = [op["operationId"].split("_")[0].replace("T-", "T") for op in operations]
    assert len(names) == 34
    assert {name.replace("T", "") for name in names} == {f"{n:02}" for n in range(1, 35) if n != 4}
    with closing(sqlite3.connect(client.app.state.path)) as db:
        counts = dict(db.execute("SELECT kind,count(*) FROM demo GROUP BY kind"))
        assert {"pr": 50, "quote": 150, "item": 30, "vendor": 50}.items() <= counts.items()


def test_briefing_partial_complete_empty(client):
    for mode in ("partial", "complete", "empty"):
        r = client.get(ROOT + "/briefing", headers={**headers("buyer"), "X-Demo-Scenario": mode})
        data = r.json()
        assert r.headers["X-Trace-Id"]
        assert data["meta"]["partial"] is (mode == "partial")
        assert bool(data["data"]["groups"]["DUE_TODAY"]) is (mode != "empty")
    assert client.get(ROOT + "/briefing", headers=headers("buyer")).json()["meta"]["failedSources"]


@pytest.mark.parametrize(
    ("values", "status"),
    [
        ({}, 401),
        (headers("requester"), 403),
        ({**headers("buyer"), "X-Stage": "bad"}, 403),
        ({**headers("buyer"), "X-Pr-Id": "pr-2"}, 404),
        ({**headers("buyer"), "X-Run-Id": "unknown"}, 404),
        ({**headers("buyer"), "X-Agent-Id": "harness"}, 403),
        ({**headers("buyer"), "X-Demo-Scenario": "revoked"}, 404),
    ],
)
def test_scope_failures_hide_data(client, values, status):
    r = client.get(ROOT + "/briefing", headers=values)
    assert r.status_code == status and r.json()["error"]["traceId"] == r.headers["X-Trace-Id"]
    assert "groups" not in r.text


@pytest.mark.parametrize(
    ("agent", "path", "missing", "status"),
    [
        ("intake", "/erp/items?code=ITEM-001", ("X-Pr-Id", "X-Pr-Line-Id"), 200),
        ("requester", "/sessions", ("X-Pr-Id", "X-Pr-Line-Id"), 200),
        ("buyer", "/sessions", ("X-Pr-Id", "X-Pr-Line-Id"), 200),
        ("requester", "/purchase-requests/pr-demo/status", ("X-Pr-Line-Id",), 200),
        # The run stays linked to pr-demo, so leaving the header out does not widen the scope.
        ("requester", "/purchase-requests/pr-3/status", ("X-Pr-Line-Id",), 404),
        ("requester", "/purchase-requests/pr-demo/status", ("X-Pr-Id",), 422),
        ("buyer", "/purchase-requests/pr-demo/status", ("X-Pr-Line-Id",), 422),
        ("buyer", "/purchase-request-lines/line-10/work-records", ("X-Pr-Line-Id",), 422),
        ("buyer", "/sessions", ("X-Run-Id",), 422),
        ("buyer", "/briefing", ("X-Stage",), 422),
        ("buyer", "/briefing", ("X-Agent-Id",), 422),
    ],
)
def test_only_chat_tools_may_omit_the_target(client, agent, path, missing, status):
    sent = {k: v for k, v in headers(agent).items() if k not in missing}
    r = client.get(ROOT + path, headers=sent)
    assert r.status_code == status, r.text
    if status == 422:
        assert r.json()["error"]["code"] == "VALIDATION_FAILED"


def test_history_scope_and_sessions(client):
    records = client.get(LINE + "/work-records", headers=headers("buyer")).json()["data"]["records"]
    assert {r["targetId"] for r in records} == {"line-10", "pr-demo"}
    assert (
        client.get(LINE + "/work-records", headers=headers("buyer", line="line-20")).status_code
        == 404
    )
    sessions = client.get(
        ROOT + "/sessions",
        params={"prNo": "PR-0001", "itemName": "볼", "itemCode": "ITEM-002"},
        headers=headers("buyer"),
    ).json()["data"]
    assert len(sessions) == 1
    assert not client.get(
        ROOT + "/sessions",
        params={"prNo": "PR-0001", "itemName": "볼", "itemCode": "ITEM-001"},
        headers=headers("buyer"),
    ).json()["data"]
    assert client.get(ROOT + "/sessions?limit=1", headers=headers("buyer")).json()["meta"][
        "nextCursor"
    ]
    assert client.get(ROOT + "/sessions?limit=101", headers=headers("buyer")).status_code == 400
    assert (
        client.get(
            ROOT + "/purchase-requests/pr-2/status",
            headers=headers("requester", pr="pr-2", line="line-30"),
        ).status_code
        == 404
    )


def test_trade_and_status(client):
    r = client.get(
        ROOT
        + "/erp/suppliers/0000000001/transactions?itemCode=ITEM-001&from=2026-01-01&to=2026-12-31",
        headers=headers("buyer"),
    )
    assert r.json()["data"]["records"][0]["unitPrice"] == 8500
    assert (
        client.get(PR + "/status", headers=headers("buyer")).json()["data"]["status"]["lines"][0][
            "itemName"
        ]
        == "밸브"
    )
    assert (
        len(
            client.get(PR + "/status?itemName=밸브", headers=headers("buyer")).json()["data"][
                "candidates"
            ]
        )
        > 1
    )


def test_intake_persists_and_reset_only_demo(tmp_path):
    path = tmp_path / "demo.sqlite"
    app = create_app(path)
    h = headers("intake")
    with TestClient(app) as c:
        assert (
            c.get(ROOT + "/erp/items?code=ITEM-001", headers=h).json()["data"]["result"] == "SINGLE"
        )
        assert c.get(ROOT + "/erp/items?name=없음", headers=h).json()["data"]["result"] == "NONE"
        assert (
            c.post(LINE + "/uom-conversion", json={"itemCode": "ITEM-001"}, headers=h).json()[
                "data"
            ]["erpQty"]
            == "10.000"
        )
        assert (
            c.post(LINE + "/uom-conversion", json={"itemCode": "ITEM-003"}, headers=h).status_code
            == 422
        )
        line = dict(
            purchaseRequestLineId="line-10",
            lineNo=10,
            itemName="밸브",
            rawText="밸브 열 개",
            requestedQty="10.000",
            requestedUom="EA",
            requestedDeliveryDate="2027-01-30",
            missingFields=[],
        )
        h["If-Match"] = '"1"'
        payload = {"versionNo": 1, "lines": [line]}
        r = c.put(PR + "/draft", json=payload, headers=h)
        assert r.json()["data"]["versionNo"] == 2
        conflict = c.put(PR + "/draft", json=payload, headers=h)
        assert (
            conflict.status_code == 409 and conflict.json()["error"]["code"] == "VERSION_MISMATCH"
        )

    def check(date, reset=False):
        with TestClient(create_app(path, reset=reset)) as c:
            lines = c.get(PR + "/status", headers=headers("buyer")).json()["data"]["status"][
                "lines"
            ]
            assert len(lines) == 2 and lines[0]["requestedDeliveryDate"] == date

    check("2027-01-30")
    check("2027-01-25", True)


def test_draft_header_names_an_edited_line(client):
    """Only a save that adds lines may leave X-Pr-Line-Id out."""
    added = {
        "lineNo": 30,
        "itemName": "너트",
        "rawText": "너트 열 개",
        "requestedQty": "10.000",
        "requestedUom": "EA",
        "requestedDeliveryDate": "2027-01-30",
        "missingFields": [],
    }
    edited = added | {"lineNo": 10, "itemName": "밸브", "rawText": "밸브 열 개"}
    other = added | {"lineNo": 20, "itemName": "볼트", "rawText": "볼트 열 개"}
    named = headers("intake")
    unnamed = {k: v for k, v in named.items() if k != "X-Pr-Line-Id"}
    version = 1
    for sent, lines, status in (
        (unnamed, [edited], 422),
        (unnamed, [added, edited], 422),
        (named, [added], 404),
        (named, [other], 404),
        (unnamed, [added], 200),
        (named, [edited, other], 200),
    ):
        r = client.put(
            PR + "/draft",
            headers=sent | {"If-Match": str(version)},
            json={"versionNo": version, "lines": lines},
        )
        assert r.status_code == status, r.text
        if status == 200:
            version += 1
            assert r.json()["data"]["versionNo"] == version


def test_reset_refuses_unrelated_db(tmp_path):
    path = tmp_path / "demo.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE customer(id INTEGER)")
    with pytest.raises(ValueError):
        create_app(path, reset=True)


def test_quotes_match_vendor_catalog(client):
    with closing(sqlite3.connect(client.app.state.path)) as db:
        ctx = Session(db)
        for row in ctx.all("quote"):
            line = ctx.require("line", row["purchaseRequestLineId"])
            assert ctx.require("vendor", row["vendorId"])["itemCode"] == line["itemCode"]


def test_new_draft_invalidates_prior_comparison(client):
    path = LINE + "/comparisons"
    quotation = headers("quotation")
    first = client.post(path, headers=quotation, json={}).json()["data"]
    payload = dict(
        versionNo=1,
        lines=[
            dict(
                lineNo=10,
                itemName="밸브",
                rawText="밸브 10개",
                requestedQty="10.000",
                requestedUom="EA",
                requestedDeliveryDate="2027-01-16",
                missingFields=[],
            )
        ],
    )
    h = headers("intake") | {"If-Match": "1"}
    assert client.put(PR + "/draft", json=payload, headers=h).status_code == 200
    r = client.post(
        LINE + "/final-reviews",
        headers=headers("handoff"),
        json=dict(basisQuoteComparisonId=first["quoteComparisonId"], explanations=[]),
    )
    assert r.status_code == 409
    updated = client.post(path, headers=quotation, json={}).json()["data"]
    assert updated["versionNo"] == 2 and not updated["rows"][0]["meetsRequestedDate"]


def test_connection_stays_open_until_a_cancelled_request_stops_using_it(tmp_path):
    path = tmp_path / "demo.sqlite"
    app = create_app(path)
    started, stopped = Event(), Event()

    def busy(ctx: Context):
        try:
            for _ in range(100_000):
                ctx.put("pr", "late", {})
                ctx.all("item")
                started.set()
        except sqlite3.ProgrammingError:  # 연결이 닫힌 뒤의 조회
            stopped.set()

    app.add_api_route("/busy", busy, name="T-05")

    async def leave_running():
        http = httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://localhost")
        request = asyncio.create_task(http.get("/busy", headers=headers("buyer")))
        assert await asyncio.to_thread(started.wait, 5) and not request.done()

    # asyncio.run은 끝날 때 남은 요청을 취소하지만 스레드의 조회는 기다리지 않는다.
    for _ in range(20):
        started.clear()
        stopped.clear()
        asyncio.run(leave_running())
        assert stopped.wait(5)
    with closing(sqlite3.connect(path)) as db:
        assert Session(db).get("pr", "late") is None
