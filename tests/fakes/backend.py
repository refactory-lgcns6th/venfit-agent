import asyncio
import json
from pathlib import Path

from langchain.tools import ToolRuntime, tool

from venfit_agent.harness.state import RunState

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class FakeBackend:
    def __init__(self):
        self.calls = []

    def tools(self):
        @tool("T-06", response_format="content_and_artifact")
        async def briefing(runtime: ToolRuntime[RunState]) -> tuple[str, dict]:
            """구매 담당자의 업무 브리핑을 조회한다."""
            self.calls.append(("T-06", runtime.context.scope))
            data = json.loads((FIXTURES / "briefing.json").read_text(encoding="utf-8"))
            return json.dumps(data, ensure_ascii=False), data

        @tool("T-26", response_format="content_and_artifact")
        async def records(runtime: ToolRuntime[RunState]) -> tuple[str, dict]:
            """현재 품목행의 업무 기록을 조회한다."""
            scope = runtime.context.scope
            self.calls.append(("T-26", scope))
            await asyncio.sleep(0)
            if scope.purchase_request_line_id == "unavailable":
                raise TimeoutError("private backend details")
            data = {"records": [], "stage": "DEMO", "onHold": False}
            return f"{scope.purchase_request_line_id}: 기록 없음", data

        return [briefing, records]
