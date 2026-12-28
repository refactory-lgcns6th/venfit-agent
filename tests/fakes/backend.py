import asyncio
import json
from collections import Counter
from pathlib import Path

from langchain.tools import ToolRuntime, tool

from venfit_agent.harness import ToolGrant
from venfit_agent.harness.state import RunContext, RunState
from venfit_agent.orchestration import MetadataGrant

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class FakePermissions:
    """One server-created demo run. Mutating this snapshot simulates a policy change."""

    def __init__(self, run: RunContext):
        self.run = run
        self.data = json.loads((FIXTURES / "tool_permissions.json").read_text(encoding="utf-8"))

    async def __call__(self, scope: RunContext) -> ToolGrant | None:
        run, data = self.run, self.data
        if (
            scope.agent_id == "requester"
            and scope.purchase_request_id in data["other_own_requests"]
        ):
            # 요청자가 말한 다른 본인 요청으로 조회 대상을 바꾼 경우. 나머지 범위는 처음 실행과 같아야 한다.
            run = run.model_copy(
                update={
                    "purchase_request_id": scope.purchase_request_id,
                    "purchase_request_line_id": None,
                }
            )
        tools = data["actors"].get(run.actor_id, {}).get(scope.agent_id)
        if run.tenant_id != data["tenant_id"] or tools is None:
            return None
        pr, line = run.purchase_request_id, run.purchase_request_line_id
        if pr != data["lines"].get(line) and (line or pr not in data["lines"].values()):
            return None
        return ToolGrant(
            scope=run.model_copy(update={"agent_id": scope.agent_id, "stage": data["stage"]}),
            running=data["running"],
            tools=frozenset(tools),
        )


async def grant_test_tools(scope: RunContext) -> ToolGrant:
    """Fixed permissions for isolated harness tests, never used by either app."""
    return ToolGrant(
        scope=scope, running=True, tools=frozenset({"T-02", "T-06", "T-10", "T-23", "T-26", "T-28"})
    )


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
