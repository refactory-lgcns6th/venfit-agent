"""오케스트레이터가 모델에 여는 조회 도구. 대상과 권한은 실행 범위로 보내고 백엔드가 확인한다."""

import json

from langchain.tools import BaseTool, ToolRuntime, tool

from ..clients.backend import ToolClient
from ..harness.state import RunState

STATUS = (
    "본인 구매요청의 진행 상태. 요청자가 PR 번호나 품목명을 말했으면 그 값을 넣는다. "
    "PR 번호와 품목명이 서로 다른 건이면 따로 조회한다."
)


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

    return [status]
