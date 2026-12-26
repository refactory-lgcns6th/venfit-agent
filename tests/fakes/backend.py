import asyncio
import json
from collections import Counter
from pathlib import Path

from langchain.tools import ToolRuntime, tool

from venfit_agent.harness.state import RunContext, RunState
from venfit_agent.orchestration import MetadataGrant

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class FakeReservations:
    """T-10 mock for one event loop. Restarting the local server resets its counters."""

    def __init__(self):
        self.counts = Counter()

    async def __call__(self, scope: RunContext) -> MetadataGrant | None:
        key = (scope.tenant_id, scope.purchase_request_id, scope.purchase_request_line_id)
        if self.counts[key] >= 3:
            return None
        targets = json.loads((FIXTURES / "metadata_targets.json").read_text(encoding="utf-8"))
        self.counts[key] += 1
        return MetadataGrant(
            scope=scope, eval_run_id=scope.task_run_id, call_no=self.counts[key], targets=targets
        )


class FakeBackend:
    briefing_fixture = "briefing.json"

    def __init__(self):
        self.calls = []

    def tools(self):
        @tool("T-06", response_format="content_and_artifact")
        async def briefing(runtime: ToolRuntime[RunState]) -> tuple[str, dict]:
            """구매 담당자의 업무 브리핑을 조회한다."""
            self.calls.append(("T-06", runtime.context.scope))
            data = json.loads((FIXTURES / self.briefing_fixture).read_text(encoding="utf-8"))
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
