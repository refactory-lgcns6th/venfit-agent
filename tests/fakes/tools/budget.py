"""Local purchase-request budgets and R-02 completion."""

from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter
from pydantic import BaseModel, Field

from .core import Context, fail

router = APIRouter()
Money = Annotated[Decimal, Field(ge=0, max_digits=20, decimal_places=12)]
Count = Annotated[int, Field(ge=0, strict=True)]


class Reservation(BaseModel, extra="forbid", str_strip_whitespace=True, str_min_length=1):
    status: Literal["STARTED"]
    agent: str
    judgmentName: str
    modelId: str
    estimatedCostUsd: Money


class Settlement(BaseModel, extra="forbid"):
    llmUsageId: UUID
    status: Literal["PASS", "FORMAT_ERROR", "CHECK_FAILED", "ERROR"]
    inputTokens: Count | None = None
    outputTokens: Count | None = None
    costUsd: Money | None = None
    latencyMs: Count | None = None
    errorType: str | None = None


# The backend refuses any other task_run.stop_reason.
STOP_REASONS = {
    "MODEL_CALL_LIMIT",
    "TOKEN_LIMIT",
    "COST_LIMIT",
    "PR_BUDGET",
    "TIME_LIMIT",
    "REPEATED_CALL",
    "VALIDATION_FAILED",
    "TOOL_NOT_ALLOWED",
    "BUYER_HOLD",
}


class Finish(BaseModel, extra="forbid"):
    status: Literal["DONE", "FAILED", "STOPPED"]
    reason: str | None = None


def remaining_budget(ctx: Context):
    models = {}
    elapsed_ms = 0
    for entry in ctx.all("llm_usage"):
        if entry["pr"] != ctx.pr or entry["status"] == "BLOCKED":
            continue
        name = entry["modelId"]
        model = models.setdefault(name, dict(modelId=name, calls=0, tokens=0, costUsd=Decimal(0)))
        model["calls"] += 1
        model["tokens"] += (entry.get("inputTokens") or 0) + (entry.get("outputTokens") or 0)
        actual = entry.get("costUsd")
        model["costUsd"] += Decimal(actual if actual is not None else entry["estimatedCostUsd"])
        elapsed_ms += entry.get("latencyMs") or 0

    # Synthetic limits for the demo PR. Personal caps are checked separately before paid calls.
    return {
        "remaining": {
            "calls": max(0, 100 - sum(m["calls"] for m in models.values())),
            "tokens": max(0, 1_000_000 - sum(m["tokens"] for m in models.values())),
            "costUsd": str(max(0, 10 - sum(m["costUsd"] for m in models.values()))),
            "timeSec": max(0, 600 - elapsed_ms // 1000),
        },
        "perModel": [{**m, "costUsd": str(m["costUsd"])} for m in models.values()],
        "metadataCalls": {
            "purchaseRequestLineId": ctx.line,
            "used": ctx.get("metadata_count", ctx.line, 0),
            "limit": 3,
        },
    }


@router.get("/runs/{taskRunId}/budget", name="T-24")
def budget(taskRunId: str, ctx: Context):
    return remaining_budget(ctx)


@router.post("/runs/{taskRunId}/usage", name="T-33")
def usage(taskRunId: str, ctx: Context, body: Reservation | Settlement):
    if isinstance(body, Reservation):
        left = remaining_budget(ctx)["remaining"]
        cost = Decimal(left["costUsd"])
        if (
            not all((left["calls"], left["tokens"], left["timeSec"], cost))
            or body.estimatedCostUsd > cost
        ):
            fail(429, "USAGE_LIMIT_REACHED")
        key = str(uuid4())
        record = {"pr": ctx.pr, "run": ctx.run, "llmUsageId": key}
    else:
        key = str(body.llmUsageId)
        record = ctx.require("llm_usage", key)
        if record["run"] != ctx.run or record["pr"] != ctx.pr:
            fail(403, "ACTION_NOT_ALLOWED")
        if record["status"] != "STARTED":
            # Local-only code, absent from the API spec. Agents must not branch on it.
            fail(409, "ALREADY_SETTLED")
    ctx.put("llm_usage", key, record | body.model_dump(mode="json"))
    return {"llmUsageId": key, "status": body.status}


@router.post("/runs/{taskRunId}/finish", name="T-34")
def finish(taskRunId: str, ctx: Context, body: Finish):
    if ctx.run != "run-demo":
        fail(403, "ACTION_NOT_ALLOWED")
    if body.status == "DONE":
        body.reason = None
    elif not (body.reason or "").strip() or (
        body.status == "STOPPED" and body.reason not in STOP_REASONS
    ):
        fail(422, "VALIDATION_FAILED")
    else:
        body.reason = body.reason[:500]
    previous = ctx.get("finished", ctx.run)
    if previous and previous != body.model_dump():
        fail(403, "ACTION_NOT_ALLOWED")
    if not previous:
        ctx.put("finished", ctx.run, body.model_dump())
    return {"taskRunId": ctx.run, "status": body.status}
