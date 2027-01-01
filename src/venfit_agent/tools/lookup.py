"""오케스트레이터가 모델에 여는 조회 도구. 대상과 권한은 실행 범위로 보내고 백엔드가 확인한다."""

import json

from langchain.tools import BaseTool, ToolRuntime, tool

from ..clients.backend import ToolClient
from ..harness.state import RunState

STATUS = (
    "본인 구매요청의 진행 상태. 요청자가 PR 번호나 품목명을 말했으면 그 값을 넣는다. "
    "PR 번호와 품목명이 서로 다른 건이면 따로 조회한다."
)

SESSIONS = (
    "본인의 지난 대화 검색. 진행 상태는 나오지 않는다. 지난 대화를 찾아 달라고 하거나, "
    "PR 번호와 품목명 없이 기간만 말했을 때 쓴다. 요청자가 말한 조건만 넣고 나머지는 비운다. "
    "기간은 마지막으로 대화한 날짜(YYYY-MM-DD)이며 시작일과 종료일을 모두 포함한다."
)
SESSIONS_SHOWN = 5


def requester_tools(client: ToolClient) -> list[BaseTool]:
    @tool("T-05", description=STATUS, response_format="content_and_artifact")
    async def status(
        runtime: ToolRuntime[RunState],
        erp_pr_no: str | None = None,
        item_name: str | None = None,
    ) -> tuple[str, dict]:
        scope = runtime.context.scope
        if not scope.purchase_request_id:
            raise ValueError("대화에 연결된 구매요청이 없습니다.")
        # 다른 요청을 찾을 때도 경로는 연결된 초안이다. 본인이 등록한 요청인지는 백엔드가 거른다.
        path = f"/purchase-requests/{scope.purchase_request_id}/status"
        query = {"erpPrNo": erp_pr_no, "itemName": item_name}
        found = await client.request(
            scope, "GET", path, params={k: v for k, v in query.items() if v}
        )
        return json.dumps(found["data"], ensure_ascii=False), found["data"]

    @tool("T-23", description=SESSIONS, response_format="content_and_artifact")
    async def sessions(
        runtime: ToolRuntime[RunState],
        pr_no: str | None = None,
        item_name: str | None = None,
        item_code: str | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> tuple[str, dict]:
        scope = runtime.context.scope
        query = {
            "prNo": pr_no,
            "itemName": item_name,
            "itemCode": item_code,
            "from": from_date,
            "to": to_date,
            # shortcut: 최근 100건(API 최대)에서만 찾음, 빈 대화가 그만큼 쌓이면 이어서 받기
            "limit": 100,
        }
        found = await client.request(
            scope, "GET", "/sessions", params={k: v for k, v in query.items() if v}
        )
        # 품목이 없는 등록 전 대화는 품목을 말하지 않고 끝난 빈 대화다.
        rows = [
            row
            for row in found["data"]
            if row["conversationId"] != scope.conversation_id
            and (row["items"] or row["linkStatus"] != "BEFORE_REGISTRATION")
        ]
        data = {"sessions": rows[:SESSIONS_SHOWN], "more": len(rows) > SESSIONS_SHOWN}
        return json.dumps(data, ensure_ascii=False), data

    return [status, sessions]
