"""Fixed demo targets come from the trusted scenario, never from arbitrary chat text.

요청자의 T-05만 모델이 고른 PR 번호와 품목명을 검색 조건으로 받는다. 본인 요청인지는 서버가 거른다.
"""

import json
from decimal import Decimal
from urllib.parse import urlsplit
from uuid import uuid4

from langchain.tools import ToolRuntime, tool

from venfit_agent.clients.backend import ToolError, send
from venfit_agent.harness.permissions import RunStoppedError
from venfit_agent.harness.state import RunState
from venfit_agent.orchestration import MetadataGrant

from .tools.server import headers

URL = "http://127.0.0.1:18081/tools/v1"
LINE = "/purchase-request-lines/line-10"
ACTORS = {("local-buyer", "buyer"), ("local-requester", "requester")}
# 요청자가 조회할 수 있는 구매요청과, 그 구매요청으로 만든 더미 실행
REQUESTER_RUNS = {"pr-demo": {"run": "chat-demo"}, "pr-3": {"pr": "pr-3", "line": "line-50"}}
LOOKUPS = {
    "T-05": ("/purchase-requests/pr-demo/status", {}, "현재 구매요청의 품목별 진행 상태"),
    "T-06": ("/briefing", {}, "오늘의 업무 브리핑"),
    "T-08": (
        "/erp/suppliers/0000000001/transactions",
        {"itemCode": "ITEM-001", "from": "2026-01-01", "to": "2026-12-31"},
        "밸브 거래 실적",
    ),
    "T-09": ("/vendors/vendor-1/meta", {"metaCodes": "QUALITY_CERT"}, "첫 업체의 품질 인증 근거"),
    "T-23": ("/sessions", {"prNo": "PR-0001"}, "예시 구매요청의 이전 대화"),
    "T-26": (LINE + "/work-records", {}, "현재 품목행과 전체 구매요청의 업무 기록"),
    "T-28": (LINE + "/recommendation", {}, "현재 품목행에 저장된 추천"),
}


class HttpTools:
    def __init__(self, url=URL, *, transport=None, scenario="partial"):
        uri = urlsplit(url.rstrip("/"))
        if (
            uri.scheme != "http"
            or uri.hostname not in {"127.0.0.1", "localhost"}
            or uri.port in {None, 8081}
            or uri.username is not None
            or uri.query
            or uri.fragment
            or uri.path != "/tools/v1"
        ):
            raise ValueError("로컬 더미 API 전용 주소를 사용하세요.")
        self.url = url.rstrip("/")
        self.transport = transport
        self.scenario = scenario

    async def request(
        self, method, path, payload=None, *, agent="harness", params=None, key=None, pr="pr-demo"
    ):
        h = headers(agent, **REQUESTER_RUNS[pr])
        h["X-Demo-Scenario"] = self.scenario
        if key:
            h["Idempotency-Key"] = str(key)
        try:
            result = await send(
                self.url, method, path, h, transport=self.transport, payload=payload, params=params
            )
        except ToolError as exc:
            if exc.code == "USAGE_LIMIT_REACHED":
                raise RunStoppedError("USAGE_LIMIT_REACHED") from None
            raise
        data = result["data"]
        if path == "/briefing":
            data["meta"] = result["meta"]
        return data

    async def check(self):
        left = (await self.request("GET", "/runs/chat-demo/budget"))["remaining"]
        if any(Decimal(str(left[k])) <= 0 for k in ("calls", "tokens", "timeSec", "costUsd")):
            raise RunStoppedError("USAGE_LIMIT_REACHED")

    def lookup(self, name, vendor_id=None):
        path, params, description = LOOKUPS[name]
        # Use only IDs from the displayed local ranking. Never interpolate user text.
        if vendor_id == "vendor-2":
            if name == "T-09":
                path, description = "/vendors/vendor-2/meta", "두 번째 합성 업체의 인증 근거"
            elif name == "T-08":
                path = "/erp/suppliers/0000000002/transactions"

        @tool(name, description=description, response_format="content_and_artifact")
        async def fetch(runtime: ToolRuntime[RunState]) -> tuple[str, dict | list]:
            scope = runtime.context.scope
            if scope.tenant_id != "demo" or (scope.actor_id, scope.agent_id) not in ACTORS:
                raise ValueError("합성 사용자만 사용할 수 있습니다.")
            if name not in {"T-06", "T-23"} and (
                scope.purchase_request_id,
                scope.purchase_request_line_id,
            ) != ("pr-demo", "line-10"):
                raise ValueError("합성 품목 범위를 확인하세요.")
            await self.check()
            data = await self.request("GET", path, agent=scope.agent_id, params=params)
            return json.dumps(data, ensure_ascii=False), data

        return fetch

    def tools(self, vendor_id=None):
        if vendor_id not in {None, "vendor-1", "vendor-2"}:
            raise ValueError("조회 가능한 합성 업체를 선택하세요.")
        return [self.lookup(name, vendor_id) for name in LOOKUPS]

    def requester_tools(self):
        @tool("T-05", response_format="content_and_artifact")
        async def status(
            runtime: ToolRuntime[RunState],
            erp_pr_no: str | None = None,
            item_name: str | None = None,
        ) -> tuple[str, dict]:
            """본인 구매요청의 진행 상태. 요청자가 PR 번호나 품목명을 말했으면 그 값을 넣는다."""
            scope = runtime.context.scope
            pr = scope.purchase_request_id
            if (scope.tenant_id, scope.actor_id, scope.agent_id) != (
                "demo",
                "local-requester",
                "requester",
            ) or pr not in REQUESTER_RUNS:
                raise ValueError("합성 요청자의 구매요청 범위를 확인하세요.")
            await self.check()
            query = {"erpPrNo": erp_pr_no, "itemName": item_name}
            data = await self.request(
                "GET",
                f"/purchase-requests/{pr}/status",
                agent=scope.agent_id,
                pr=pr,
                params={k: v for k, v in query.items() if v},
            )
            return json.dumps(data, ensure_ascii=False), data

        return [status, self.lookup("T-23"), self.lookup("T-26")]

    async def reserve(self, scope):
        if scope.agent_id != "recommendation" or scope.purchase_request_line_id != "line-10":
            return None
        await self.check()
        targets = {"vendor-1": ["QUALITY_CERT"]}
        body = {
            "purchaseRequestLineId": scope.purchase_request_line_id,
            "targets": [{"vendorId": k, "metaCodes": v} for k, v in targets.items()],
            "triggerKind": "BUYER_REQUEST",
        }
        try:
            result = await self.request(
                "POST", "/metadata/collect", body, agent=scope.agent_id, key=uuid4()
            )
        except ToolError as exc:
            if exc.code == "METADATA_LIMIT_REACHED":
                return None
            raise
        return MetadataGrant(
            scope=scope, eval_run_id=result["evalRunId"], call_no=result["callNo"], targets=targets
        )


def summary(name, data):
    if name == "T-05":
        return "\n".join(f"{r['itemName']} · {r['stage']}" for r in data["status"]["lines"])
    if name == "T-08":
        return f"거래 상태 {data['tradingStatus']} · 조회 결과 {data['status']} · 거래 실적 {len(data['records'])}건"
    if name == "T-09":
        return (
            "\n".join(f"{v['value']} · {v['status']}" for v in data["values"]) or "확인된 인증 없음"
        )
    if name == "T-23":
        return (
            "\n".join(f"{r['conversationId']} · {', '.join(r['prNos'])}" for r in data)
            or "이전 대화 없음"
        )
    if name == "T-26":
        return (
            "\n".join(f"{r['targetId']} · {r.get('detail', r['kind'])}" for r in data["records"])
            or "기록 없음"
        )
    if name == "T-28":
        return (
            "\n".join(
                f"{v['vendorName']} · {v['reason']}"
                for v in data["runs"][0]["vendors"]
                if v.get("rank")
            )
            or "저장된 추천 없음"
        )
    raise ValueError("등록되지 않은 조회입니다.")
